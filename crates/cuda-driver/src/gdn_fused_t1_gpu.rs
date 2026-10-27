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
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt.wrapping_mul(40_503));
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
    let wa: Vec<u16> = synth(HV * N_EMBD, 7)
        .iter()
        .map(|v| bf_bits(v * 0.05))
        .collect();
    let wb: Vec<u16> = synth(HV * N_EMBD, 8)
        .iter()
        .map(|v| bf_bits(v * 0.05))
        .collect();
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
    let mut history = c.history.clone();
    let mut h = vec![0f32; C];
    for ch in 0..C {
        let (v0, v1, v2, x) = (
            history[ch * 3],
            history[ch * 3 + 1],
            history[ch * 3 + 2],
            c.qkv[ch],
        );
        let sum = v0 * c.conv[ch * 4]
            + v1 * c.conv[ch * 4 + 1]
            + v2 * c.conv[ch * 4 + 2]
            + x * c.conv[ch * 4 + 3];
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
    Reference {
        history,
        h,
        gate,
        beta,
        y,
        state,
    }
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
    buffer.copy_from(
        &bits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    Ok(buffer)
}
fn download<'c>(buffer: &DeviceBuffer<'c>, count: usize) -> Result<Vec<f32>> {
    let bytes = buffer.copy_to_owned(count * 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect())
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
    let mut qkv = c.qkv.clone();
    if poison_qkv {
        qkv[17] = f32::NAN;
    }
    let qkv_b = upload(context, &qkv)?;
    let z_b = upload(context, &c.z)?;
    let hist_b = upload(context, &c.history)?;
    let conv_b = upload(context, &c.conv)?;
    let h_b = context.allocate(C * 4)?;
    let mixed_b = upload(context, &c.mixed)?;
    let wa_b = upload_bf(context, &c.wa)?;
    let wb_b = upload_bf(context, &c.wb)?;
    let dt_b = upload(context, &c.dt)?;
    let a_b = upload(context, &c.a)?;
    let gate_b = context.allocate(HV * 4)?;
    let beta_b = context.allocate(HV * 4)?;
    let gamma_b = upload(context, &c.gamma)?;
    let y_b = context.allocate(VALUES * 4)?;
    let resident = upload(context, &c.state)?;
    let next_state = if from_resident {
        context.allocate(STATE_WORDS * 4)?
    } else {
        upload(context, &c.state)?
    };
    let refusal = (|| -> Result<Option<GdnFusedStage>> {
        let mut prefix = owner.begin()?;
        prefix.scan_inputs(&qkv_b, &z_b)?;
        prefix.seed_state(
            if from_resident { Some(&resident) } else { None },
            &next_state,
        )?;
        prefix.conv_l2(&hist_b, &conv_b, &h_b, EPS)?;
        prefix.ab(&mixed_b, &wa_b, &wb_b, &dt_b, &a_b, &gate_b, &beta_b)?;
        prefix.step_norm(&gamma_b, &y_b, EPS)?;
        prefix.fetch_candidate()?;
        let completion = prefix.finish()?;
        if let Some(stage) = completion.numerical_refusal() {
            return Ok(Some(stage));
        }
        let (state, history) = completion
            .into_fetched()
            .map_err(|_| Error::InvalidQwenShape)?;
        let want = reference(c);
        close("history", &history, &want.history)?;
        close("state", &state, &want.state)?;
        close("h", &download(&h_b, C)?, &want.h)?;
        close("gate", &download(&gate_b, HV)?, &want.gate)?;
        close("beta", &download(&beta_b, HV)?, &want.beta)?;
        close("y", &download(&y_b, VALUES)?, &want.y)?;
        // The immutable prior (bound only on the key-hit run) is never written.
        if from_resident && download(&resident, STATE_WORDS)? != c.state {
            return mismatch("resident prior state was modified");
        }
        Ok(None)
    })();
    let mut cleanup = Ok(());
    for buffer in [
        qkv_b, z_b, hist_b, conv_b, h_b, mixed_b, wa_b, wb_b, dt_b, a_b, gate_b, beta_b, gamma_b,
        y_b, resident, next_state,
    ] {
        cleanup = combine(cleanup, buffer.release());
    }
    let refusal = refusal?;
    cleanup?;
    Ok(refusal)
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
        if run(&context, &mut owner, &c, false, false)?.is_some() {
            return mismatch("unexpected refusal (miss)");
        }
        if run(&context, &mut owner, &c, true, false)?.is_some() {
            return mismatch("unexpected refusal (hit)");
        }
        // A non-finite projected QKV is the earliest refusal and the owner stays usable.
        if run(&context, &mut owner, &c, false, true)? != Some(GdnFusedStage::Qkv) {
            return mismatch("non-finite qkv not refused at the first stage");
        }
        if run(&context, &mut owner, &c, true, false)?.is_some() {
            return mismatch("owner unusable after a refusal");
        }
        owner.close()
    })();
    let leaked = context.allocated_bytes();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(leaked, 0, "bytes still allocated after close");
}
