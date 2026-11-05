//! Moved out of the parent module by STRA-338: impl Fixture, fn run_case.

#[allow(unused_imports)]
use super::*;

impl<'a> Fixture<'a> {
    pub(super) fn new(context: &'a Context<'_>, tokens: usize, poison: Poison) -> Result<Self> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        let host_mixed = pattern(tokens * N, 1, 37, 1.0 / 32.0, 0.5);
        let mut host_dm = pattern(tokens * SELECTED * N, 5, 31, 1.0 / 64.0, 0.25);
        if poison.dm {
            host_dm[0] = f32::from_bits(0x7fc0_0001);
        }
        let bf16_matrix = |count: usize, salt: usize| -> Vec<u8> {
            pattern(count, salt, 11, 1.0 / 64.0, 0.08)
                .into_iter()
                .flat_map(|v| bf_bits(v).to_le_bytes())
                .collect()
        };
        Ok(Self {
            mixed: upload(context, &bytes_of(&host_mixed))?,
            mixed_h: blank(tokens * N * 2)?,
            mixed_bf: blank(tokens * N * 2)?,
            mixed_bf_lo: blank(tokens * N * 2)?,
            router_w: upload(context, &bf16_matrix(EXPERTS * N, 7))?,
            logits: blank(tokens * EXPERTS * 4)?,
            ids: blank(tokens * SELECTED * 4)?,
            weights: blank(tokens * SELECTED * 4)?,
            gate_w: upload(context, &q8_0(FF, N, 1).0)?,
            up_w: upload(context, &q8_0(FF, N, 2).0)?,
            down_w: upload(context, &q8_0(N, FF, 3).0)?,
            scalar_w: upload(context, &bf16_matrix(N, 9))?,
            scratch: blank(MOE_BATCH_SCRATCH_BYTES)?,
            sgate: blank(tokens * FF * 4)?,
            sup: blank(tokens * FF * 4)?,
            sh_h: blank(tokens * FF * 2)?,
            shared: blank(tokens * N * 4)?,
            sg: blank(tokens * 4)?,
            dm: upload(context, &bytes_of(&host_dm))?,
            bo: blank(tokens * N * 4)?,
            host_mixed,
            host_dm,
        })
    }
    pub(super) fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.mixed,
            self.mixed_h,
            self.mixed_bf,
            self.mixed_bf_lo,
            self.router_w,
            self.logits,
            self.ids,
            self.weights,
            self.gate_w,
            self.up_w,
            self.down_w,
            self.scalar_w,
            self.scratch,
            self.sgate,
            self.sup,
            self.sh_h,
            self.shared,
            self.sg,
            self.dm,
            self.bo,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
}

/// One complete program for `tokens` rows with or without the optional combine and the lo passes.
pub(super) fn run_case(
    context: &Context<'_>,
    batch: &mut MoePrefillBatch<'_>,
    tokens: usize,
    poison: Poison,
    with_combine: bool,
    with_lo: bool,
    expect: Option<MoeBatchStage>,
) -> Result<()> {
    let fixture = Fixture::new(context, tokens, poison)?;
    let gemm = HostGemm {
        poison,
        captured: RefCell::new(Captured::default()),
        calls: Cell::new(0),
    };
    // A reversed permutation: the combine must follow the row map, not the identity.
    let slot: Vec<i32> = (0..(tokens * SELECTED) as i32).rev().collect();
    let result = (|| -> Result<()> {
        let mut prefix = batch.begin(tokens, &gemm)?;
        let lo = with_lo.then_some(&fixture.mixed_bf_lo);
        let program = (|| -> Result<()> {
            prefix.pack_mixed(&fixture.mixed, &fixture.mixed_h, &fixture.mixed_bf, lo)?;
            prefix.route(
                &fixture.router_w,
                &fixture.logits,
                &fixture.ids,
                &fixture.weights,
            )?;
            prefix.shared_gate(
                GdnNativeFormat::Q8_0,
                &fixture.gate_w,
                &fixture.scratch,
                &fixture.sgate,
            )?;
            prefix.shared_up(
                GdnNativeFormat::Q8_0,
                &fixture.up_w,
                &fixture.scratch,
                &fixture.sup,
            )?;
            prefix.swiglu(&fixture.sh_h)?;
            prefix.shared_down(
                GdnNativeFormat::Q8_0,
                &fixture.down_w,
                &fixture.scratch,
                &fixture.shared,
            )?;
            prefix.shared_scalar(&fixture.scalar_w, &fixture.sg)?;
            if with_combine {
                prefix.combine(&fixture.dm, &slot, &fixture.bo)?;
            }
            Ok(())
        })();
        let completion = prefix.finish();
        program?;
        let completion = completion?;
        if completion.numerical_refusal() != expect {
            return mismatch("refusal stage differs from the expected earliest stage");
        }
        let route = completion.into_route();
        if expect.is_some() {
            return match route {
                Err(stage) if Some(stage) == expect => Ok(()),
                _ => mismatch("refused window must withhold its route"),
            };
        }
        let route = route.map_err(|_| Error::InvalidDriverValue("clean window lost its route"))?;
        check_clean(
            &fixture,
            &gemm,
            tokens,
            &route,
            with_combine,
            with_lo,
            &slot,
        )
    })();
    combine(result, fixture.release())
}
