//! Fixture of the MoE prefill GPU smoke test: uploaded inputs and blank outputs (images, routing, experts,
//! products), the Window describing one program run, and run_case/run_window which enqueue the full program.

use super::{
    Captured, Cell, Context, DeviceBuffer, EXPERTS, Error, Experts, FF, Fixture, GdnNativeFormat, HostGemm, Images,
    MOE_BATCH_SCRATCH_BYTES, MoeBatchPrefix, MoeBatchStage, MoePrefillBatch, N, Poison, Products, RefCell, Result,
    Routing, SELECTED, bf_bits, bytes_of, check_clean, combine, mismatch, pattern, q8_0, upload,
};

fn blank<'a>(context: &'a Context<'_>, bytes: usize) -> Result<DeviceBuffer<'a>> {
    upload(context, &vec![0; bytes])
}
fn bf16_matrix(count: usize, salt: usize) -> Vec<u8> {
    pattern(count, salt, 11, 1.0 / 64.0, 0.08).into_iter().flat_map(|v| bf_bits(v).to_le_bytes()).collect()
}
impl<'a> Fixture<'a> {
    pub(super) fn new(context: &'a Context<'_>, tokens: usize, poison: Poison) -> Result<Self> {
        let host_mixed = pattern(tokens * N, 1, 37, 1.0 / 32.0, 0.5);
        let mut host_dm = pattern(tokens * SELECTED * N, 5, 31, 1.0 / 64.0, 0.25);
        if poison.dm {
            host_dm[0] = f32::from_bits(0x7fc0_0001);
        }
        Ok(Self {
            images: Images::new(context, tokens, &host_mixed)?,
            routing: Routing::new(context, tokens)?,
            experts: Experts::new(context)?,
            products: Products::new(context, tokens, &host_dm)?,
            host_mixed,
            host_dm,
        })
    }
    pub(super) fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.images.mixed,
            self.images.mixed_h,
            self.images.mixed_bf,
            self.images.mixed_bf_lo,
            self.routing.router_w,
            self.routing.logits,
            self.routing.ids,
            self.routing.weights,
            self.experts.gate_w,
            self.experts.up_w,
            self.experts.down_w,
            self.experts.scalar_w,
            self.experts.scratch,
            self.products.sgate,
            self.products.sup,
            self.products.sh_h,
            self.products.shared,
            self.products.sg,
            self.products.dm,
            self.products.bo,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
}
impl<'a> Images<'a> {
    fn new(context: &'a Context<'_>, tokens: usize, host_mixed: &[f32]) -> Result<Self> {
        Ok(Self {
            mixed: upload(context, &bytes_of(host_mixed))?,
            mixed_h: blank(context, tokens * N * 2)?,
            mixed_bf: blank(context, tokens * N * 2)?,
            mixed_bf_lo: blank(context, tokens * N * 2)?,
        })
    }
}
impl<'a> Routing<'a> {
    fn new(context: &'a Context<'_>, tokens: usize) -> Result<Self> {
        Ok(Self {
            router_w: upload(context, &bf16_matrix(EXPERTS * N, 7))?,
            logits: blank(context, tokens * EXPERTS * 4)?,
            ids: blank(context, tokens * SELECTED * 4)?,
            weights: blank(context, tokens * SELECTED * 4)?,
        })
    }
}
impl<'a> Experts<'a> {
    fn new(context: &'a Context<'_>) -> Result<Self> {
        Ok(Self {
            gate_w: upload(context, &q8_0(FF, N, 1).0)?,
            up_w: upload(context, &q8_0(FF, N, 2).0)?,
            down_w: upload(context, &q8_0(N, FF, 3).0)?,
            scalar_w: upload(context, &bf16_matrix(N, 9))?,
            scratch: blank(context, MOE_BATCH_SCRATCH_BYTES)?,
        })
    }
}
impl<'a> Products<'a> {
    fn new(context: &'a Context<'_>, tokens: usize, host_dm: &[f32]) -> Result<Self> {
        Ok(Self {
            sgate: blank(context, tokens * FF * 4)?,
            sup: blank(context, tokens * FF * 4)?,
            sh_h: blank(context, tokens * FF * 2)?,
            shared: blank(context, tokens * N * 4)?,
            sg: blank(context, tokens * 4)?,
            dm: upload(context, &bytes_of(host_dm))?,
            bo: blank(context, tokens * N * 4)?,
        })
    }
}

/// One complete program for `tokens` rows with or without the optional combine and the lo passes.
pub(super) fn run_case(
    context: &Context<'_>,
    batch: &mut MoePrefillBatch<'_>,
    window: Window,
    poison: Poison,
) -> Result<()> {
    let tokens = window.tokens;
    let fixture = Fixture::new(context, tokens, poison)?;
    let gemm = HostGemm { poison, captured: RefCell::new(Captured::default()), calls: Cell::new(0) };
    // A reversed permutation: the combine must follow the row map, not the identity.
    let slot: Vec<i32> = (0..(tokens * SELECTED) as i32).rev().collect();
    let result = run_window(batch, &fixture, &gemm, window, &slot);
    combine(result, fixture.release())
}
/// Shape of one program run: its rows, the optional stages and the earliest refusal it must report.
#[derive(Clone, Copy)]
pub(super) struct Window {
    pub(super) tokens: usize,
    pub(super) with_combine: bool,
    pub(super) with_lo: bool,
    pub(super) expect: Option<MoeBatchStage>,
}
impl Window {
    /// A window of `tokens` rows with the optional stages and the earliest refusal the run must report.
    pub(super) fn new(tokens: usize, with_combine: bool, with_lo: bool, expect: Option<MoeBatchStage>) -> Self {
        Self { tokens, with_combine, with_lo, expect }
    }
}
fn run_window(
    batch: &mut MoePrefillBatch<'_>,
    fixture: &Fixture<'_>,
    gemm: &HostGemm,
    window: Window,
    slot: &[i32],
) -> Result<()> {
    let Window { tokens, with_combine, with_lo, expect } = window;
    let mut prefix = batch.begin(tokens, gemm)?;
    let lo = with_lo.then_some(&fixture.images.mixed_bf_lo);
    let program = enqueue_program(&mut prefix, fixture, lo, with_combine.then_some(slot));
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
    check_clean(fixture, gemm, window, &route, slot)
}
fn enqueue_program<'l>(
    prefix: &mut MoeBatchPrefix<'l, '_>,
    fixture: &'l Fixture<'l>,
    lo: Option<&'l DeviceBuffer<'l>>,
    combine_slot: Option<&[i32]>,
) -> Result<()> {
    let (images, routing, experts, products) = (&fixture.images, &fixture.routing, &fixture.experts, &fixture.products);
    prefix.pack_mixed(&images.mixed, &images.mixed_h, &images.mixed_bf, lo)?;
    prefix.route(&routing.router_w, &routing.logits, &routing.ids, &routing.weights)?;
    prefix.shared_gate(GdnNativeFormat::Q8_0, &experts.gate_w, &experts.scratch, &products.sgate)?;
    prefix.shared_up(GdnNativeFormat::Q8_0, &experts.up_w, &experts.scratch, &products.sup)?;
    prefix.swiglu(&products.sh_h)?;
    prefix.shared_down(GdnNativeFormat::Q8_0, &experts.down_w, &experts.scratch, &products.shared)?;
    prefix.shared_scalar(&experts.scalar_w, &products.sg)?;
    if let Some(slot) = combine_slot {
        prefix.combine(&products.dm, slot, &products.bo)?;
    }
    Ok(())
}
