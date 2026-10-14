//! Root-only ignored smoke of the Strata-prefill GDN program (option B). It
//! proves transport, order, geometry, immutability, refusal and cleanup of the
//! new program with synthetic data and a host-side stand-in for the closed
//! cuBLAS adapter. It is NOT the Original17 prefill numerical gate: tensors
//! produced by the real adapter and the captured prompt-path references are
//! compared by that separate gate, never by this test.
use super::*;
use crate::Driver;
use std::cell::{Cell, RefCell};

const ENABLE: &str = "LELEKA_STRA169_RUN_GDN_BATCH";
const EPS: f32 = GDN_BATCH_EPSILON;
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

// ---------------------------------------------------------------- host reference of the original kernels
struct Reference {
    h: Vec<f32>,
    next_history: Vec<f32>,
    next_state: Vec<f32>,
    y: Vec<f32>,
    y16: Vec<u16>,
}
#[allow(clippy::too_many_arguments)] // The fixed operands of the original program.
fn reference(
    tokens: usize,
    qkv: &[f32],
    z: &[f32],
    ab: &[f32],
    history: &[f32],
    conv_w: &[f32],
    dt: &[f32],
    a: &[f32],
    gamma: &[f32],
    state: &[f32],
) -> Reference {
    let mut gate = vec![0f32; tokens * HV];
    let mut beta = vec![0f32; tokens * HV];
    for t in 0..tokens {
        for h in 0..HV {
            let v = ab[t * 2 * HV + h] + dt[h];
            gate[t * HV + h] = (if v > 20.0 { v } else { v.exp().ln_1p() }) * a[h];
            beta[t * HV + h] = sigm(ab[t * 2 * HV + HV + h]);
        }
    }
    let mut h = vec![0f32; tokens * C];
    for c in 0..C {
        let (mut v0, mut v1, mut v2) = (history[c * 3], history[c * 3 + 1], history[c * 3 + 2]);
        let w = &conv_w[c * 4..c * 4 + 4];
        for t in 0..tokens {
            let x = qkv[t * C + c];
            let s = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
            h[t * C + c] = s / (1.0 + (-s).exp());
            (v0, v1, v2) = (v1, v2, x);
        }
    }
    let mut next_history = vec![0f32; HISTORY_WORDS];
    for c in 0..C {
        for k in 0..3 {
            let t = tokens as isize - 3 + k as isize;
            next_history[c * 3 + k] = if t >= 0 {
                qkv[t as usize * C + c]
            } else {
                history[c * 3 + (t + 3) as usize]
            };
        }
    }
    for t in 0..tokens {
        for head in 0..2 * 16 {
            let x = &mut h[t * C + head * S..t * C + head * S + S];
            let ss: f32 = x.iter().map(|v| v * v).sum();
            let scale = 1.0 / (ss + EPS).sqrt();
            x.iter_mut().for_each(|v| *v *= scale);
        }
    }
    let mut next_state = state.to_vec();
    let mut y = vec![0f32; tokens * ZV];
    for head in 0..HV {
        let qh = head % 16;
        for t in 0..tokens {
            let q = &h[t * C + qh * S..t * C + qh * S + S];
            let k = &h[t * C + 16 * S + qh * S..t * C + 16 * S + qh * S + S];
            let g = gate[t * HV + head].exp();
            for col in 0..S {
                let mut kv = 0f32;
                for row in 0..S {
                    kv += next_state[(row * HV + head) * S + col] * k[row];
                }
                let delta = (h[t * C + 2 * 16 * S + head * S + col] - g * kv) * beta[t * HV + head];
                let mut o = 0f32;
                for row in 0..S {
                    let at = (row * HV + head) * S + col;
                    next_state[at] = g * next_state[at] + k[row] * delta;
                    o += next_state[at] * q[row];
                }
                y[t * ZV + head * S + col] = o / (S as f32).sqrt();
            }
        }
    }
    let mut y16 = vec![0u16; tokens * ZV];
    for t in 0..tokens {
        for head in 0..HV {
            let at = t * ZV + head * S;
            let ss: f32 = y[at..at + S].iter().map(|v| v * v).sum();
            for col in 0..S {
                let v = y[at + col] / (ss / S as f32 + EPS).sqrt() * gamma[col] * sigm(z[at + col]);
                y[at + col] = v;
                y16[at + col] = f16_bits(v);
            }
        }
    }
    Reference {
        h,
        next_history,
        next_state,
        y,
        y16,
    }
}

// ---------------------------------------------------------------- host stand-in for the cuBLAS adapter
#[derive(Default, Clone, Copy)]
struct Poison {
    z: bool,
    ab: bool,
    dt: bool,
    state: bool,
}
#[derive(Default)]
struct Captured {
    scratch: Vec<(usize, Vec<u16>)>, // (rows, FP16 matrix prefix)
    x: Vec<(usize, Vec<u8>)>,        // (depth, activation bytes)
    y: Vec<(usize, Vec<f32>)>,       // (rows, result words written by call)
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
                let at = t * ldy + y_offset + n;
                out[at] = acc + beta * out[at];
            }
        }
        if self.poison.z && rows == ZV {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        if self.poison.ab && rows == HV {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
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

struct Fixture<'a> {
    mixed: DeviceBuffer<'a>,
    mixed_h: DeviceBuffer<'a>,
    mixed_bf: DeviceBuffer<'a>,
    mixed_bf_lo: DeviceBuffer<'a>,
    qkv_w: DeviceBuffer<'a>,
    z_w: DeviceBuffer<'a>,
    out_w: DeviceBuffer<'a>,
    alpha_w: DeviceBuffer<'a>,
    beta_w: DeviceBuffer<'a>,
    scratch: DeviceBuffer<'a>,
    qkv: DeviceBuffer<'a>,
    z: DeviceBuffer<'a>,
    ab: DeviceBuffer<'a>,
    dt: DeviceBuffer<'a>,
    a: DeviceBuffer<'a>,
    gate: DeviceBuffer<'a>,
    beta: DeviceBuffer<'a>,
    history: DeviceBuffer<'a>,
    conv_w: DeviceBuffer<'a>,
    next_history: DeviceBuffer<'a>,
    h: DeviceBuffer<'a>,
    state: DeviceBuffer<'a>,
    next_state: DeviceBuffer<'a>,
    y: DeviceBuffer<'a>,
    gamma: DeviceBuffer<'a>,
    y16: DeviceBuffer<'a>,
    bo: DeviceBuffer<'a>,
    // host copies of the immutable inputs
    host_mixed: Vec<f32>,
    host_history: Vec<f32>,
    host_conv_w: Vec<f32>,
    host_dt: Vec<f32>,
    host_a: Vec<f32>,
    host_gamma: Vec<f32>,
    host_state: Vec<f32>,
}
impl<'a> Fixture<'a> {
    fn new(context: &'a Context<'_>, tokens: usize, poison: Poison) -> Result<Self> {
        let blank = |bytes: usize| upload(context, &vec![0; bytes]);
        let mut dt = vec![-2.0f32; HV];
        if poison.dt {
            dt[0] = f32::INFINITY;
        }
        let host_mixed = pattern(tokens * N, 1, 37, 1.0 / 32.0, 0.5);
        let host_history = pattern(HISTORY_WORDS, 2, 13, 1.0 / 128.0, 0.04);
        let host_conv_w: Vec<f32> = (0..4 * C)
            .map(|i| [0.25, 0.5, -0.25, 0.125][i % 4])
            .collect();
        let host_a = vec![-1.0f32; HV];
        let host_gamma = pattern(S, 3, 7, 1.0 / 16.0, 0.0)
            .iter()
            .map(|v| v + 0.5)
            .collect::<Vec<_>>();
        let mut host_state = pattern(STATE_WORDS, 4, 19, 1.0 / 2048.0, 0.004);
        if poison.state {
            host_state[STATE_WORDS - 1] = f32::from_bits(0x7fc0_0001);
        }
        let bf16_weights = |salt: usize| -> Vec<u8> {
            pattern(HV * N, salt, 11, 1.0 / 64.0, 0.08)
                .into_iter()
                .flat_map(|v| bf_bits(v).to_le_bytes())
                .collect()
        };
        Ok(Self {
            mixed: upload(context, &bytes_of(&host_mixed))?,
            mixed_h: blank(tokens * N * 2)?,
            mixed_bf: blank(tokens * N * 2)?,
            mixed_bf_lo: blank(tokens * N * 2)?,
            qkv_w: upload(context, &q8_0(C, N, 1).0)?,
            z_w: upload(context, &q8_0(ZV, N, 2).0)?,
            out_w: upload(context, &q8_0(N, ZV, 3).0)?,
            alpha_w: upload(context, &bf16_weights(5))?,
            beta_w: upload(context, &bf16_weights(6))?,
            scratch: blank(C * N * 2)?,
            qkv: blank(tokens * C * 4)?,
            z: blank(tokens * ZV * 4)?,
            ab: blank(tokens * 2 * HV * 4)?,
            dt: upload(context, &bytes_of(&dt))?,
            a: upload(context, &bytes_of(&host_a))?,
            gate: blank(tokens * HV * 4)?,
            beta: blank(tokens * HV * 4)?,
            history: upload(context, &bytes_of(&host_history))?,
            conv_w: upload(context, &bytes_of(&host_conv_w))?,
            next_history: blank(HISTORY_WORDS * 4)?,
            h: blank(tokens * C * 4)?,
            state: upload(context, &bytes_of(&host_state))?,
            next_state: blank(STATE_WORDS * 4)?,
            y: blank(tokens * ZV * 4)?,
            gamma: upload(context, &bytes_of(&host_gamma))?,
            y16: blank(tokens * ZV * 2)?,
            bo: blank(tokens * N * 4)?,
            host_mixed,
            host_history,
            host_conv_w,
            host_dt: dt,
            host_a,
            host_gamma,
            host_state,
        })
    }
    fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.mixed,
            self.mixed_h,
            self.mixed_bf,
            self.mixed_bf_lo,
            self.qkv_w,
            self.z_w,
            self.out_w,
            self.alpha_w,
            self.beta_w,
            self.scratch,
            self.qkv,
            self.z,
            self.ab,
            self.dt,
            self.a,
            self.gate,
            self.beta,
            self.history,
            self.conv_w,
            self.next_history,
            self.h,
            self.state,
            self.next_state,
            self.y,
            self.gamma,
            self.y16,
            self.bo,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
}

fn mismatch<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidDriverValue(what))
}

/// One complete program for `tokens` rows; returns the completion and, when the
/// program finished clean, the checks against the host reference.
fn run_case(
    context: &Context<'_>,
    batch: &mut GdnPrefillBatch<'_>,
    tokens: usize,
    poison: Poison,
    expect: Option<GdnBatchStage>,
) -> Result<()> {
    let fixture = Fixture::new(context, tokens, poison)?;
    let gemm = HostGemm {
        poison,
        captured: RefCell::new(Captured::default()),
        calls: Cell::new(0),
    };
    let result = (|| -> Result<()> {
        let mut prefix = batch.begin(tokens, &gemm)?;
        let program = (|| -> Result<()> {
            prefix.pack_mixed(
                &fixture.mixed,
                &fixture.mixed_h,
                &fixture.mixed_bf,
                Some(&fixture.mixed_bf_lo),
            )?;
            prefix.project_qkv(
                GdnNativeFormat::Q8_0,
                &fixture.qkv_w,
                &fixture.scratch,
                &fixture.qkv,
            )?;
            prefix.project_z(
                GdnNativeFormat::Q8_0,
                &fixture.z_w,
                &fixture.scratch,
                &fixture.z,
            )?;
            prefix.project_alpha_beta(&fixture.alpha_w, &fixture.beta_w, &fixture.ab)?;
            prefix.gates(&fixture.dt, &fixture.a, &fixture.gate, &fixture.beta)?;
            prefix.conv(
                &fixture.history,
                &fixture.conv_w,
                &fixture.next_history,
                &fixture.h,
            )?;
            prefix.l2()?;
            prefix.recurrence(&fixture.state, &fixture.next_state, &fixture.y)?;
            prefix.out_norm(&fixture.gamma, &fixture.y16)?;
            prefix.project_out(
                GdnNativeFormat::Q8_0,
                &fixture.out_w,
                &fixture.scratch,
                &fixture.bo,
            )
        })();
        let completion = prefix.finish();
        program?;
        let completion = completion?;
        if completion.numerical_refusal() != expect {
            return mismatch("refusal stage differs from the expected earliest stage");
        }
        // The immutable inputs are untouched in every case.
        if read(&fixture.state)? != bytes_of(&fixture.host_state)
            || read(&fixture.history)? != bytes_of(&fixture.host_history)
        {
            return mismatch("prior state or history was modified");
        }
        let history = completion.into_next_history();
        if expect.is_some() {
            return match history {
                Err(stage) if Some(stage) == expect => Ok(()),
                _ => mismatch("refused batch must withhold its history"),
            };
        }
        let history =
            history.map_err(|_| Error::InvalidDriverValue("clean batch lost its history"))?;
        check_clean(&fixture, &gemm, tokens, &history)
    })();
    combine(result, fixture.release())
}

fn check_clean(
    f: &Fixture<'_>,
    gemm: &HostGemm,
    tokens: usize,
    next_history: &[f32],
) -> Result<()> {
    // Five projections' FP16 matrices, the images and four GEMM calls with the lo pass.
    let captured = gemm.captured.borrow();
    if gemm.calls.get() != 3 + 4 || captured.x.len() != 7 {
        return mismatch("unexpected GEMM call sequence");
    }
    // Dequantization is exact against the host transcription of group32<8>.
    for ((rows, half), (r, c, salt)) in
        captured
            .scratch
            .iter()
            .zip([(C, N, 1usize), (ZV, N, 2), (N, ZV, 3)])
    {
        if *rows != r || half != &q8_0(r, c, salt).1 {
            return mismatch("dequantized FP16 weights differ from the original group32<Q8_0>");
        }
    }
    // The images of `mixed`.
    let (h_img, bf_img, lo_img) = (
        halves_of(&read(&f.mixed_h)?),
        halves_of(&read(&f.mixed_bf)?),
        halves_of(&read(&f.mixed_bf_lo)?),
    );
    for (i, &s) in f.host_mixed.iter().enumerate() {
        let hi = bf_bits(s);
        if h_img[i] != f16_bits(s) || bf_img[i] != hi || lo_img[i] != bf_bits(s - bf_value(hi)) {
            return mismatch("mixed images differ from bf()/bf_lo()/hf()");
        }
    }
    // Downstream kernels against the host reference built from the adapter's own outputs.
    let by_rows = |rows: usize, nth: usize| -> Option<&Vec<f32>> {
        captured
            .y
            .iter()
            .filter(|(r, _)| *r == rows)
            .nth(nth)
            .map(|(_, y)| y)
    };
    let qkv = by_rows(C, 0).ok_or(Error::InvalidDriverValue("qkv call missing"))?;
    let z = by_rows(ZV, 0).ok_or(Error::InvalidDriverValue("z call missing"))?;
    // alpha, alpha(lo), beta, beta(lo): the last call holds the complete interleaved ab.
    let ab = captured
        .y
        .iter()
        .rev()
        .find(|(r, _)| *r == HV)
        .map(|(_, y)| y)
        .ok_or(Error::InvalidDriverValue("ab calls missing"))?;
    let want = reference(
        tokens,
        qkv,
        z,
        ab,
        &f.host_history,
        &f.host_conv_w,
        &f.host_dt,
        &f.host_a,
        &f.host_gamma,
        &f.host_state,
    );
    if next_history != want.next_history.as_slice() {
        return mismatch("next history is not the exact last three inputs");
    }
    let h = words_of(&read(&f.h)?);
    let state = words_of(&read(&f.next_state)?);
    let y = words_of(&read(&f.y)?);
    let y16 = halves_of(&read(&f.y16)?);
    for (name, got, expected) in [
        ("conv+l2", &h, &want.h),
        ("next state", &state, &want.next_state),
        ("normalized output", &y, &want.y),
    ] {
        if got.len() != expected.len()
            || got
                .iter()
                .zip(expected)
                .any(|(g, e)| !g.is_finite() || !close(*g, *e, 2e-4))
        {
            return Err(Error::InvalidDriverValue(match name {
                "conv+l2" => "conv+l2 differs from the host reference",
                "next state" => "next state differs from the host reference",
                _ => "normalized output differs from the host reference",
            }));
        }
    }
    if y16
        .iter()
        .zip(&want.y16)
        .any(|(g, e)| !close(f16_value(*g), f16_value(*e), 4e-3))
    {
        return mismatch("y16 differs from the host reference");
    }
    // The Out GEMM consumed exactly the device y16.
    let last = captured
        .x
        .last()
        .ok_or(Error::InvalidDriverValue("out call missing"))?;
    if last.0 != ZV || halves_of(&last.1) != y16 {
        return mismatch("Out GEMM did not read the y16 image");
    }
    Ok(())
}

#[test]
#[ignore = "Root-only GPU qualification; never run by the source owner"]
fn strata_prefill_gdn_program_runs_in_order_refuses_earliest_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(768 * 1024 * 1024).unwrap();
    let result = (|| -> Result<()> {
        let mut batch = context.gdn_prefill_batch()?;
        if batch.allocated_bytes() != STATUS_BYTES {
            return mismatch("unexpected owner charge");
        }
        // Serial-conv chunk, tiled-conv chunk, then the same owner again.
        for tokens in [2, 70, 5] {
            run_case(&context, &mut batch, tokens, Poison::default(), None)?;
        }
        // Earliest stage in program order wins and the owner stays usable.
        run_case(
            &context,
            &mut batch,
            4,
            Poison {
                z: true,
                ab: true,
                ..Poison::default()
            },
            Some(GdnBatchStage::Z),
        )?;
        run_case(
            &context,
            &mut batch,
            4,
            Poison {
                ab: true,
                ..Poison::default()
            },
            Some(GdnBatchStage::Ab),
        )?;
        run_case(
            &context,
            &mut batch,
            4,
            Poison {
                dt: true,
                ..Poison::default()
            },
            Some(GdnBatchStage::Gate),
        )?;
        // A non-finite prior state is caught by the recurrence kernel's own witness
        // before the final-state scan could see it.
        run_case(
            &context,
            &mut batch,
            4,
            Poison {
                state: true,
                ..Poison::default()
            },
            Some(GdnBatchStage::StateSteps),
        )?;
        run_case(&context, &mut batch, 3, Poison::default(), None)?;
        // Admission refusals leave nothing behind.
        let idle = HostGemm {
            poison: Poison::default(),
            captured: RefCell::new(Captured::default()),
            calls: Cell::new(0),
        };
        if batch.begin(0, &idle).is_ok() || batch.begin(GDN_BATCH_MAX_TOKENS + 1, &idle).is_ok() {
            return mismatch("token bounds not enforced");
        }
        batch.close()
    })();
    let leaked = context.allocated_bytes();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(leaked, 0, "bytes still allocated after close");
}
