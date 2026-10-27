//! Root-only ignored smoke of the Strata-prefill MoE router / shared-expert program. It proves transport, order,
//! geometry, refusal and cleanup of the new program with synthetic data and a host-side stand-in for the closed
//! cuBLAS adapter. It is NOT the Original17 prefill numerical gate: tensors produced by the real adapter and the
//! captured prompt-path references are compared by that separate gate.
use super::*;
use crate::Driver;
use std::cell::{Cell, RefCell};

const ENABLE: &str = "LELEKA_STRA169_RUN_MOE_PREFILL_BATCH";
const Q8_0_BLOCK: usize = 34;

// ---------------------------------------------------------------- host numerics helpers
fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn words_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}
fn halves_of(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect()
}
fn f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        if rem > mid || (rem == mid && h & 1 == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}
fn f16_value(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        let v = man as f32 * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (man << 13))
}
fn bf_bits(f: f32) -> u16 {
    let mut u = f.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}
fn bf_value(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset)
        .collect()
}
fn close(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

/// Q8_0 blocks of a `rows x cols` matrix and its exact FP16 dequantization.
fn q8_0(rows: usize, cols: usize, salt: usize) -> (Vec<u8>, Vec<u16>) {
    let mut blocks = Vec::with_capacity(rows * cols / 32 * Q8_0_BLOCK);
    let mut half = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for b in 0..cols / 32 {
            let scale = f16_bits(0.0078125 * (1 + (r + b + salt) % 3) as f32);
            blocks.extend_from_slice(&scale.to_le_bytes());
            for j in 0..32 {
                let q = ((r * 31 + b * 17 + j * 5 + salt) % 41) as i32 - 20;
                blocks.push(q as i8 as u8);
                half.push(f16_bits(q as f32 * f16_value(scale)));
            }
        }
    }
    (blocks, half)
}

// ---------------------------------------------------------------- host stand-in for the cuBLAS adapter
#[derive(Default, Clone, Copy)]
struct Poison {
    logits: bool,
    sg: bool,
    dm: bool,
}
#[derive(Default)]
struct Captured {
    scratch: Vec<(usize, Vec<u16>)>, // (rows, FP16 matrix prefix) of every f16 call
    x: Vec<(usize, Vec<u8>)>,        // (depth, activation bytes) of every call
    y: Vec<(usize, Vec<f32>)>,       // (rows, result words) of every call
}
struct HostGemm {
    poison: Poison,
    captured: RefCell<Captured>,
    calls: Cell<usize>,
}
impl HostGemm {
    fn run(
        &self,
        bf16: bool,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        let mut xb = vec![0u8; x.len()];
        x.copy_to(&mut xb)?;
        let mut wb = vec![0u8; w.len()];
        w.copy_to(&mut wb)?;
        let mut yb = vec![0u8; y.len()];
        y.copy_to(&mut yb)?;
        let value = |bits: u16| {
            if bf16 {
                bf_value(bits)
            } else {
                f16_value(bits)
            }
        };
        let xh = halves_of(&xb);
        let wh = halves_of(&wb);
        let mut out = words_of(&yb);
        let GemmShape {
            tokens,
            rows,
            depth,
            ldy,
            y_offset,
            beta,
        } = shape;
        if xh.len() < tokens * depth || wh.len() < rows * depth || out.len() < tokens * ldy {
            return Err(Error::InvalidQwenShape);
        }
        for t in 0..tokens {
            for n in 0..rows {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += value(xh[t * depth + (7 * n + k) % depth])
                        * value(wh[n * depth + (3 * k + n) % depth]);
                }
                // A tiny per-column ramp keeps every router logit distinct (no ties in the top-10 reference).
                let at = t * ldy + y_offset + n;
                out[at] = acc + n as f32 * 1e-4 + beta * out[at];
            }
        }
        if self.poison.logits && rows == EXPERTS {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        if self.poison.sg && rows == 1 {
            out[tokens - 1] = f32::from_bits(0x7fc0_0001);
        }
        y.context
            .driver
            .api
            .copy_from(y.handle.ok_or(Error::ContextPoisoned)?, &bytes_of(&out))?;
        let mut captured = self.captured.borrow_mut();
        if !bf16 {
            captured.scratch.push((rows, wh[..rows * depth].to_vec()));
        }
        captured.x.push((depth, xb));
        captured.y.push((rows, out));
        Ok(())
    }
}
impl GdnGemm for HostGemm {
    fn stream(&self) -> GdnStream {
        // The host stand-in copies synchronously on the default stream.
        GdnStream::default_stream()
    }
    fn f16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.run(false, x, w, y, shape)
    }
    fn bf16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.run(true, x, w, y, shape)
    }
}

// ---------------------------------------------------------------- buffers
fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()).map(|()| unreachable!()),
    }
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
fn mismatch<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidDriverValue(what))
}

struct Fixture<'a> {
    mixed: DeviceBuffer<'a>,
    mixed_h: DeviceBuffer<'a>,
    mixed_bf: DeviceBuffer<'a>,
    mixed_bf_lo: DeviceBuffer<'a>,
    router_w: DeviceBuffer<'a>,
    logits: DeviceBuffer<'a>,
    ids: DeviceBuffer<'a>,
    weights: DeviceBuffer<'a>,
    gate_w: DeviceBuffer<'a>,
    up_w: DeviceBuffer<'a>,
    down_w: DeviceBuffer<'a>,
    scalar_w: DeviceBuffer<'a>,
    scratch: DeviceBuffer<'a>,
    sgate: DeviceBuffer<'a>,
    sup: DeviceBuffer<'a>,
    sh_h: DeviceBuffer<'a>,
    shared: DeviceBuffer<'a>,
    sg: DeviceBuffer<'a>,
    dm: DeviceBuffer<'a>,
    bo: DeviceBuffer<'a>,
    host_mixed: Vec<f32>,
    host_dm: Vec<f32>,
}
impl<'a> Fixture<'a> {
    fn new(context: &'a Context<'_>, tokens: usize, poison: Poison) -> Result<Self> {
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
    fn release(self) -> Result<()> {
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
fn run_case(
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

fn check_clean(
    f: &Fixture<'_>,
    gemm: &HostGemm,
    tokens: usize,
    route: &MoeRouteBatch,
    with_combine: bool,
    with_lo: bool,
    slot: &[i32],
) -> Result<()> {
    let captured = gemm.captured.borrow();
    // router (hi [+ lo]), gate, up, down, scalar (hi [+ lo])
    let expected_calls = 1 + usize::from(with_lo) + 3 + 1 + usize::from(with_lo);
    if gemm.calls.get() != expected_calls || captured.x.len() != expected_calls {
        return mismatch("unexpected GEMM call sequence");
    }
    // Dequantization is exact against the host transcription of group32<Q8_0>.
    for ((rows, half), (r, c, salt)) in
        captured
            .scratch
            .iter()
            .zip([(FF, N, 1usize), (FF, N, 2), (N, FF, 3)])
    {
        if *rows != r || half != &q8_0(r, c, salt).1 {
            return mismatch(
                "dequantized FP16 shared weights differ from the original group32<Q8_0>",
            );
        }
    }
    // The images of `mixed`.
    let (h_img, bf_img) = (
        halves_of(&read(&f.mixed_h)?),
        halves_of(&read(&f.mixed_bf)?),
    );
    let lo_img = if with_lo {
        halves_of(&read(&f.mixed_bf_lo)?)
    } else {
        Vec::new()
    };
    for (i, &s) in f.host_mixed.iter().enumerate() {
        let hi = bf_bits(s);
        if h_img[i] != f16_bits(s)
            || bf_img[i] != hi
            || (with_lo && lo_img[i] != bf_bits(s - bf_value(hi)))
        {
            return mismatch("mixed images differ from bf()/bf_lo()/hf()");
        }
    }
    // Route against a host softmax / top-10 of the adapter's own logits.
    let logits = captured
        .y
        .iter()
        .rev()
        .find(|(rows, _)| *rows == EXPERTS)
        .map(|(_, y)| y)
        .ok_or(Error::InvalidDriverValue("router call missing"))?;
    for t in 0..tokens {
        let row = &logits[t * EXPERTS..(t + 1) * EXPERTS];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let probabilities: Vec<f32> = {
            let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            exps.iter().map(|v| v / total).collect()
        };
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &b| {
            probabilities[b]
                .total_cmp(&probabilities[a])
                .then(a.cmp(&b))
        });
        let picked = &order[..SELECTED];
        let sum: f32 = picked
            .iter()
            .map(|&e| probabilities[e])
            .sum::<f32>()
            .max(6.103515625e-5);
        for (rank, &expert) in picked.iter().enumerate() {
            if route.ids[t * SELECTED + rank] != expert as i32
                || !close(
                    route.weights[t * SELECTED + rank],
                    probabilities[expert] / sum,
                    2e-4,
                )
            {
                return mismatch("route differs from the host softmax / top-10");
            }
        }
    }
    // Shared expert H = hf_sat(silu(gate) * up) as FP16.
    let by_rows = |rows: usize, nth: usize| -> Option<&Vec<f32>> {
        captured
            .y
            .iter()
            .filter(|(r, _)| *r == rows)
            .nth(nth)
            .map(|(_, y)| y)
    };
    let gate = by_rows(FF, 0).ok_or(Error::InvalidDriverValue("gate call missing"))?;
    let up = by_rows(FF, 1).ok_or(Error::InvalidDriverValue("up call missing"))?;
    let h = halves_of(&read(&f.sh_h)?);
    for i in 0..tokens * FF {
        let a = gate[i];
        let want = (a / (1.0 + (-a).exp()) * up[i]).clamp(-65504.0, 65504.0);
        if !close(f16_value(h[i]), f16_value(f16_bits(want)), 4e-3) {
            return mismatch("swiglu_pair differs from the host reference");
        }
    }
    // The down GEMM consumed exactly the device H.
    let down_x = captured
        .x
        .get(3 + usize::from(with_lo))
        .ok_or(Error::InvalidDriverValue("down call missing"))?;
    if down_x.0 != FF || halves_of(&down_x.1) != h {
        return mismatch("down GEMM did not read the H image");
    }
    if with_combine {
        let shared = by_rows(N, 0).ok_or(Error::InvalidDriverValue("down result missing"))?;
        let sg = captured
            .y
            .last()
            .map(|(_, y)| y)
            .ok_or(Error::InvalidDriverValue("scalar call missing"))?;
        let bo = words_of(&read(&f.bo)?);
        for t in 0..tokens {
            for d in 0..N {
                let mut s = 0f32;
                for k in 0..SELECTED {
                    s = route.weights[t * SELECTED + k]
                        .mul_add(f.host_dm[slot[t * SELECTED + k] as usize * N + d], s);
                }
                let want = s + shared[t * N + d] * sigm(sg[t]);
                if !close(bo[t * N + d], want, 2e-4) {
                    return mismatch("combine differs from the host reference");
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Root-only GPU qualification; never run by the source owner"]
fn strata_prefill_moe_program_runs_in_order_refuses_earliest_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(512 * 1024 * 1024).unwrap();
    let result = (|| -> Result<()> {
        let mut batch = context.moe_prefill_batch()?;
        if batch.allocated_bytes() != STATUS_BYTES + SLOT_BYTES {
            return mismatch("unexpected owner charge");
        }
        let clean = Poison::default();
        // Router only + shared, combine, lo passes, and the bounds of one window.
        run_case(&context, &mut batch, 3, clean, true, false, None)?;
        run_case(&context, &mut batch, 64, clean, false, false, None)?;
        run_case(&context, &mut batch, 9, clean, true, true, None)?;
        run_case(&context, &mut batch, 1, clean, true, false, None)?;
        // Earliest stage in program order wins and the owner stays usable.
        run_case(
            &context,
            &mut batch,
            4,
            Poison {
                logits: true,
                sg: true,
                ..clean
            },
            false,
            false,
            Some(MoeBatchStage::Logits),
        )?;
        run_case(
            &context,
            &mut batch,
            4,
            Poison { sg: true, ..clean },
            false,
            false,
            Some(MoeBatchStage::Sg),
        )?;
        run_case(
            &context,
            &mut batch,
            4,
            Poison { dm: true, ..clean },
            true,
            false,
            Some(MoeBatchStage::Bo),
        )?;
        run_case(&context, &mut batch, 3, clean, true, false, None)?;
        // Admission refusals leave nothing behind.
        let idle = HostGemm {
            poison: clean,
            captured: RefCell::new(Captured::default()),
            calls: Cell::new(0),
        };
        if batch.begin(0, &idle).is_ok() || batch.begin(MOE_BATCH_MAX_TOKENS + 1, &idle).is_ok() {
            return mismatch("token bounds not enforced");
        }
        batch.close()
    })();
    let leaked = context.allocated_bytes();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(leaked, 0, "bytes still allocated after close");
}
