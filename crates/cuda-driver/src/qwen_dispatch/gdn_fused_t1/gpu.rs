//! Root-only ignored smoke of the Original fused T1 GDN program. It proves transport, order, geometry, prior
//! immutability, earliest-stage refusal and cleanup with synthetic data and a serial host reference of the three
//! Original kernels (tolerance-based: the device kernels use FMA contraction and warp-shuffle reduction trees, so
//! the host reference is a sanity bound, NOT a bit-exactness proof). It is NOT the Original17 numerical gate: tensors
//! of the real model compared against the captured Original T1 references are that separate gate.
use super::*;
use crate::Driver;

const ENABLE: &str = "LELEKA_STRA169_RUN_GDN_FUSED_T1";
const EPS: f32 = 1e-6;

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn bf_bits(f: f32) -> u16 {
    let mut u = f.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}
fn bf_value(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
fn mismatch<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidDriverValue(what))
}
/// Deterministic small values in about [-0.5, 0.5].
fn synth(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt.wrapping_mul(40_503));
            ((x >> 8) % 1000) as f32 / 1000.0 - 0.5
        })
        .collect()
}
struct Case {
    qkv: Vec<f32>,
    z: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
    conv: Vec<f32>,
    mixed: Vec<f32>,
    wa: Vec<u16>,
    wb: Vec<u16>,
    dt: Vec<f32>,
    a: Vec<f32>,
    gamma: Vec<f32>,
}
fn case() -> Case {
    let wa: Vec<u16> = synth(HV * N_EMBD, 7).iter().map(|v| bf_bits(v * 0.05)).collect();
    let wb: Vec<u16> = synth(HV * N_EMBD, 8).iter().map(|v| bf_bits(v * 0.05)).collect();
    Case {
        qkv: synth(C, 1),
        z: synth(VALUES, 2),
        history: synth(HISTORY_WORDS, 3),
        state: synth(STATE_WORDS, 4).iter().map(|v| v * 0.1).collect(),
        conv: synth(4 * C, 5),
        mixed: synth(N_EMBD, 6),
        wa,
        wb,
        dt: synth(HV, 9),
        a: synth(HV, 10).iter().map(|v| -v.abs() - 0.1).collect(),
        gamma: synth(S, 11).iter().map(|v| v + 1.0).collect(),
    }
}
struct Reference {
    history: Vec<f32>,
    h: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
    y: Vec<f32>,
    state: Vec<f32>,
}
fn reference(c: &Case) -> Reference {
    let (history, h) = reference_conv_l2(c);
    let (gate, beta) = reference_ab(c);
    let (state, y) = reference_step_norm(c, &h, [&gate, &beta]);
    Reference { history, h, gate, beta, y, state }
}
/// `fused_gdn_conv_l2`: the convolution + SiLU of every channel (updating the history) and the L2 norms of Q/K.
fn reference_conv_l2(c: &Case) -> (Vec<f32>, Vec<f32>) {
    let mut history = c.history.clone();
    let mut h = vec![0f32; C];
    for ch in 0..C {
        let (v0, v1, v2, x) = (history[ch * 3], history[ch * 3 + 1], history[ch * 3 + 2], c.qkv[ch]);
        let sum = v0 * c.conv[ch * 4] + v1 * c.conv[ch * 4 + 1] + v2 * c.conv[ch * 4 + 2] + x * c.conv[ch * 4 + 3];
        history[ch * 3] = v1;
        history[ch * 3 + 1] = v2;
        history[ch * 3 + 2] = x;
        h[ch] = sum / (1.0 + (-sum).exp());
    }
    for head in 0..(2 * HK) {
        let ss: f32 = h[head * S..(head + 1) * S].iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss + EPS).sqrt();
        for v in &mut h[head * S..(head + 1) * S] {
            *v *= scale;
        }
    }
    (history, h)
}
/// `fused_gdn_ab`: gate = softplus(alpha . x + dt) * ssm_a, beta = sigmoid(beta . x).
fn reference_ab(c: &Case) -> (Vec<f32>, Vec<f32>) {
    let mut gate = vec![0f32; HV];
    let mut beta = vec![0f32; HV];
    for r in 0..HV {
        let mut aa = 0f32;
        let mut ab = 0f32;
        for j in 0..N_EMBD {
            aa += bf_value(c.wa[r * N_EMBD + j]) * c.mixed[j];
            ab += bf_value(c.wb[r * N_EMBD + j]) * c.mixed[j];
        }
        let v = aa + c.dt[r];
        let sp = if v > 20.0 { v } else { v.exp().ln_1p() };
        gate[r] = sp * c.a[r];
        beta[r] = 1.0 / (1.0 + (-ab).exp());
    }
    (gate, beta)
}
/// `fused_gdn_step_norm`: the in-place state update, the readout and the per-head norm / ssm_norm / sigmoid(z) gate.
fn reference_step_norm(c: &Case, h: &[f32], [gate, beta]: [&[f32]; 2]) -> (Vec<f32>, Vec<f32>) {
    let mut state = c.state.clone();
    let mut y = vec![0f32; VALUES];
    for head in 0..HV {
        let qh = head % HK;
        let g = gate[head].exp();
        let mut oc = [0f32; S];
        for col in 0..S {
            let mut kv = 0f32;
            for row in 0..S {
                kv += state[(row * HV + head) * S + col] * h[QK + qh * S + row];
            }
            let delta = (h[2 * QK + head * S + col] - g * kv) * beta[head];
            let mut o = 0f32;
            for row in 0..S {
                let s = &mut state[(row * HV + head) * S + col];
                *s = g * *s + h[QK + qh * S + row] * delta;
                o += *s * h[qh * S + row];
            }
            oc[col] = o / (S as f32).sqrt();
        }
        let ss: f32 = oc.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / S as f32 + EPS).sqrt();
        for col in 0..S {
            let zz = c.z[head * S + col];
            y[head * S + col] = oc[col] * scale * c.gamma[col] / (1.0 + (-zz).exp());
        }
    }
    (state, y)
}
const QK: usize = 2048;
const HK: usize = 16;

fn close(name: &'static str, got: &[f32], want: &[f32]) -> Result<()> {
    if got.len() != want.len() {
        return mismatch(name);
    }
    for (g, w) in got.iter().zip(want) {
        if !g.is_finite() || (g - w).abs() > 2e-3 * w.abs().max(1.0) {
            return mismatch(name);
        }
    }
    Ok(())
}
fn upload<'c>(context: &'c Context<'c>, values: &[f32]) -> Result<DeviceBuffer<'c>> {
    let mut buffer = context.allocate(values.len() * 4)?;
    buffer.copy_from(&bytes_of(values))?;
    Ok(buffer)
}
fn upload_bf<'c>(context: &'c Context<'c>, bits: &[u16]) -> Result<DeviceBuffer<'c>> {
    let mut buffer = context.allocate(bits.len() * 2)?;
    buffer.copy_from(&bits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    Ok(buffer)
}
fn download<'c>(buffer: &DeviceBuffer<'c>, count: usize) -> Result<Vec<f32>> {
    let bytes = buffer.copy_to_owned(count * 4)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect())
}

/// One program run. `from_resident`: seed the candidate state by the device copy of a resident mirror instead of a
/// host upload. `poison_qkv`: put a NaN into the QKV input. Returns the refusal stage, if any.
fn run(
    context: &Context<'_>,
    owner: &mut GdnFusedT1<'_>,
    c: &Case,
    from_resident: bool,
    poison_qkv: bool,
) -> Result<Option<GdnFusedStage>> {
    let buffers = RunBuffers::upload(context, c, from_resident, poison_qkv)?;
    let refusal = drive(owner, &buffers, c, from_resident);
    let cleanup = buffers.release();
    let refusal = refusal?;
    cleanup?;
    Ok(refusal)
}

/// Every device buffer of one run.
struct RunBuffers<'c> {
    qkv: DeviceBuffer<'c>,
    z: DeviceBuffer<'c>,
    hist: DeviceBuffer<'c>,
    conv: DeviceBuffer<'c>,
    h: DeviceBuffer<'c>,
    mixed: DeviceBuffer<'c>,
    wa: DeviceBuffer<'c>,
    wb: DeviceBuffer<'c>,
    dt: DeviceBuffer<'c>,
    a: DeviceBuffer<'c>,
    gate: DeviceBuffer<'c>,
    beta: DeviceBuffer<'c>,
    gamma: DeviceBuffer<'c>,
    y: DeviceBuffer<'c>,
    resident: DeviceBuffer<'c>,
    next_state: DeviceBuffer<'c>,
}

impl<'c> RunBuffers<'c> {
    fn upload(context: &'c Context<'c>, c: &Case, from_resident: bool, poison_qkv: bool) -> Result<Self> {
        let [qkv, z, hist, conv, h] = Self::upload_signals(context, c, poison_qkv)?;
        let [mixed, wa, wb, dt, a] = Self::upload_projections(context, c)?;
        let [gate, beta, gamma, y, resident] = Self::upload_outputs(context, c)?;
        let next_state = if from_resident { context.allocate(STATE_WORDS * 4)? } else { upload(context, &c.state)? };
        Ok(Self { qkv, z, hist, conv, h, mixed, wa, wb, dt, a, gate, beta, gamma, y, resident, next_state })
    }

    /// The QKV (optionally with a NaN), Z, history and convolution uploads and the blank `h`.
    fn upload_signals(context: &'c Context<'c>, c: &Case, poison_qkv: bool) -> Result<[DeviceBuffer<'c>; 5]> {
        let mut qkv = c.qkv.clone();
        if poison_qkv {
            qkv[17] = f32::NAN;
        }
        Ok([
            upload(context, &qkv)?,
            upload(context, &c.z)?,
            upload(context, &c.history)?,
            upload(context, &c.conv)?,
            context.allocate(C * 4)?,
        ])
    }

    /// The mixed input, the alpha and beta weights, `dt` and `a`.
    fn upload_projections(context: &'c Context<'c>, c: &Case) -> Result<[DeviceBuffer<'c>; 5]> {
        Ok([
            upload(context, &c.mixed)?,
            upload_bf(context, &c.wa)?,
            upload_bf(context, &c.wb)?,
            upload(context, &c.dt)?,
            upload(context, &c.a)?,
        ])
    }

    /// The blank gate, beta and `y`, the gamma upload and the resident prior state.
    fn upload_outputs(context: &'c Context<'c>, c: &Case) -> Result<[DeviceBuffer<'c>; 5]> {
        Ok([
            context.allocate(HV * 4)?,
            context.allocate(HV * 4)?,
            upload(context, &c.gamma)?,
            context.allocate(VALUES * 4)?,
            upload(context, &c.state)?,
        ])
    }

    /// Releases every buffer in upload order; failures fold in order.
    fn release(self) -> Result<()> {
        let mut cleanup = Ok(());
        for buffer in [
            self.qkv,
            self.z,
            self.hist,
            self.conv,
            self.h,
            self.mixed,
            self.wa,
            self.wb,
            self.dt,
            self.a,
            self.gate,
            self.beta,
            self.gamma,
            self.y,
            self.resident,
            self.next_state,
        ] {
            cleanup = combine(cleanup, buffer.release());
        }
        cleanup
    }
}

/// The whole program over `b`: the refusal stage, or none once the candidate matched the host reference.
fn drive<'c>(
    owner: &mut GdnFusedT1<'_>,
    b: &'c RunBuffers<'c>,
    c: &Case,
    from_resident: bool,
) -> Result<Option<GdnFusedStage>> {
    let mut prefix = owner.begin()?;
    queue_program(&mut prefix, b, from_resident)?;
    let completion = prefix.finish()?;
    if let Some(stage) = completion.numerical_refusal() {
        return Ok(Some(stage));
    }
    let (state, history) = completion.into_fetched().map_err(|_| Error::InvalidQwenShape)?;
    check_candidate(b, c, from_resident, (&state, &history))?;
    Ok(None)
}

/// The six stages of the program, in order, up to the candidate fetch.
fn queue_program<'c>(prefix: &mut GdnFusedPrefix<'c, '_>, b: &'c RunBuffers<'c>, from_resident: bool) -> Result<()> {
    prefix.scan_inputs(&b.qkv, &b.z)?;
    prefix.seed_state(if from_resident { Some(&b.resident) } else { None }, &b.next_state)?;
    prefix.conv_l2(&b.hist, &b.conv, &b.h, EPS)?;
    prefix.ab(GdnAbBuffers {
        mixed: &b.mixed,
        w_alpha: &b.wa,
        w_beta: &b.wb,
        dt: &b.dt,
        ssm_a: &b.a,
        gate: &b.gate,
        beta: &b.beta,
    })?;
    prefix.step_norm(&b.gamma, &b.y, EPS)?;
    prefix.fetch_candidate()
}

/// The device intermediates against the host reference.
fn check_intermediates(b: &RunBuffers<'_>, want: &Reference) -> Result<()> {
    close("h", &download(&b.h, C)?, &want.h)?;
    close("gate", &download(&b.gate, HV)?, &want.gate)?;
    close("beta", &download(&b.beta, HV)?, &want.beta)?;
    close("y", &download(&b.y, VALUES)?, &want.y)
}

/// The fetched candidate and the device intermediates against the host reference; the resident prior is untouched.
fn check_candidate(b: &RunBuffers<'_>, c: &Case, from_resident: bool, fetched: (&[f32], &[f32])) -> Result<()> {
    let want = reference(c);
    close("history", fetched.1, &want.history)?;
    close("state", fetched.0, &want.state)?;
    check_intermediates(b, &want)?;
    // The immutable prior (bound only on the key-hit run) is never written.
    if from_resident && download(&b.resident, STATE_WORDS)? != c.state {
        return mismatch("resident prior state was modified");
    }
    Ok(())
}

#[test]
#[ignore = "Root-only GPU qualification; never run by the source owner"]
fn original_fused_t1_gdn_program_runs_in_order_refuses_earliest_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(256 * 1024 * 1024).unwrap();
    let result = (|| -> Result<()> {
        let mut owner = context.gdn_fused_t1()?;
        if owner.allocated_bytes() != GDN_FUSED_T1_PERSISTENT_BYTES {
            return mismatch("unexpected owner charge");
        }
        let c = case();
        // Candidate seeded by a host upload (key miss), then by the device copy of the resident mirror (key hit).
        expect_clean(&context, &mut owner, &c, false, "unexpected refusal (miss)")?;
        expect_clean(&context, &mut owner, &c, true, "unexpected refusal (hit)")?;
        // A non-finite projected QKV is the earliest refusal and the owner stays usable.
        if run(&context, &mut owner, &c, false, true)? != Some(GdnFusedStage::Qkv) {
            return mismatch("non-finite qkv not refused at the first stage");
        }
        expect_clean(&context, &mut owner, &c, true, "owner unusable after a refusal")?;
        owner.close()
    })();
    let leaked = context.allocated_bytes();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(leaked, 0, "bytes still allocated after close");
}

/// One clean run: no refusal, or `what`.
fn expect_clean(
    context: &Context<'_>,
    owner: &mut GdnFusedT1<'_>,
    c: &Case,
    from_resident: bool,
    what: &'static str,
) -> Result<()> {
    if run(context, owner, c, from_resident, false)?.is_some() {
        return mismatch(what);
    }
    Ok(())
}
