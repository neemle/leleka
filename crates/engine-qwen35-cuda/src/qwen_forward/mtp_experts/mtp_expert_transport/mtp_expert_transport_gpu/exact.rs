//! Original reference chain and fixtures of the MTP expert transport proof (GPU tests only).
//! Builds a synthetic expert bank, runs each routed expert and the shared expert through the original stages with
//! every stage read back, and checks the retained transport matches that baseline bit for bit.

#[cfg(test)]
use super::compose_observed;
use super::{
    BANK_BYTES, BLOB_BYTES, Cell, Context, DenseFormat, DeviceBuffer, Env, Error, ExpertWeights, FF, IDS, N, Original,
    ProjectionKind, ProjectionSpec, ROUTE, Result, Role, SelectedRoute, allocate, download, download_bytes, release,
    upload,
};

pub(super) fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
pub(super) fn bytes<'ctx>(ctx: &'ctx Context<'ctx>, values: &[u8]) -> DeviceBuffer<'ctx> {
    let mut out = ctx.allocate(values.len()).unwrap();
    out.copy_from(values).unwrap();
    out
}
/// One matrix of an expert blob: palette codes per row and alternating-sign scales per chunk.
fn fill_blob_part(
    blob: &mut [u8],
    expert: usize,
    (rows, columns, codes, scales, chunks): (usize, usize, usize, usize, usize),
) {
    let palette = [0xe4, 0x39, 0x4e, 0x93];
    for row in 0..rows {
        for col in 0..columns {
            blob[codes + row * columns + col] = palette[(expert + row * 3 + col * 5 + col / 8) % 4];
        }
        for chunk in 0..chunks {
            // Literal half 2^-10, alternating sign with distinct rows.
            let half = 0x1400u16 | if (row + chunk + expert).is_multiple_of(2) { 0 } else { 0x8000 };
            let at = scales + (row * chunks + chunk) * 2;
            blob[at..at + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
}
pub(super) fn bank_fixture() -> Vec<u8> {
    let mut bank = vec![0; BANK_BYTES];
    for expert in IDS {
        let base = expert as usize * BLOB_BYTES;
        let blob = &mut bank[base..base + BLOB_BYTES];
        for part in [(1280, 640, 0, 1_228_800, 40), (2560, 160, 819_200, 1_331_200, 10)] {
            fill_blob_part(blob, expert as usize, part);
        }
    }
    bank
}
pub(super) fn matrix(rows: usize, columns: usize, half: u16, seed: usize) -> Vec<u8> {
    let mut result = Vec::with_capacity(rows * columns / 32 * 34);
    for row in 0..rows {
        for block in 0..columns / 32 {
            result.extend_from_slice(&half.to_le_bytes());
            for lane in 0..32 {
                result.push((((row + 3 * (block * 32 + lane) + seed) % 11) as i8 - 5) as u8);
            }
        }
    }
    result
}
pub(super) fn scalar_matrix() -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let v = ((i % 7) as f32 - 3.) / 1024.;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
pub(super) fn original_project(
    ctx: &Context<'_>,
    w: &DeviceBuffer<'_>,
    x: &[f32],
    rows: usize,
    columns: usize,
) -> Box<[f32]> {
    let x = upload(ctx, x).unwrap();
    let mut out = allocate(ctx, rows).unwrap();
    ctx.project_q8_1(w, &x, &mut out, ProjectionSpec { rows, columns, kind: ProjectionKind::Dense(DenseFormat::Q8_0) })
        .unwrap();
    let result = download(&out, rows).unwrap();
    release([x, out]).unwrap();
    result
}
/// The gate/up, hidden and down stage values of one expert, each read back.
type ExpertStages = (Box<[f32]>, Box<[f32]>, Box<[f32]>);

/// One expert's original S2 chain: gate/up, swiglu, hidden quantizer, down; each stage read back.
fn routed_expert(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    expert: u32,
    (q, scales): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
) -> ExpertStages {
    let mut gu = allocate(ctx, 2 * FF).unwrap();
    let selected = leleka_cuda_driver::MtpS2SelectedExpert { bank, expert };
    ctx.mtp_s2_gate_up_full(selected, leleka_cuda_driver::MtpQuantizedInput { values: q, scales }, &mut gu).unwrap();
    let gu_values = download(&gu, 2 * FF).unwrap();
    let mut hidden = allocate(ctx, FF).unwrap();
    ctx.mtp_swiglu_640(&gu, &mut hidden).unwrap();
    let hidden_values = download(&hidden, FF).unwrap();
    gu.release().unwrap();
    let mut hq = ctx.allocate(680).unwrap();
    let mut hs = allocate(ctx, 20).unwrap();
    ctx.mtp_quantize_scaled_640(&hidden, &mut hq, &mut hs).unwrap();
    download(&hs, 20).unwrap();
    hidden.release().unwrap();
    let mut down = allocate(ctx, N).unwrap();
    let hidden = leleka_cuda_driver::MtpQuantizedInput { values: &hq, scales: &hs };
    ctx.mtp_s2_down_full(leleka_cuda_driver::MtpS2SelectedExpert { bank, expert }, hidden, &mut down).unwrap();
    let down_values = download(&down, N).unwrap();
    release([hq, hs, down]).unwrap();
    (gu_values, hidden_values, down_values)
}
/// The gate/up, hidden and down stage values of every routed expert, each read back.
type RoutedStages = (Vec<Box<[f32]>>, Vec<Box<[f32]>>, Vec<Box<[f32]>>);

fn routed_originals(ctx: &Context<'_>, bank: &DeviceBuffer<'_>, x: &DeviceBuffer<'_>) -> RoutedStages {
    let mut q = ctx.allocate(2720).unwrap();
    let mut scales = allocate(ctx, 80).unwrap();
    ctx.mtp_quantize_scaled_2560(x, &mut q, &mut scales).unwrap();
    download(&scales, 80).unwrap();
    let (mut routed_gu, mut routed_hidden, mut routed) = (Vec::new(), Vec::new(), Vec::new());
    for expert in IDS {
        let (gu, hidden, down) = routed_expert(ctx, bank, expert, (&q, &scales));
        routed_gu.push(gu);
        routed_hidden.push(hidden);
        routed.push(down);
    }
    release([q, scales]).unwrap();
    (routed_gu, routed_hidden, routed)
}
/// Original shared expert chain: gate/up projections, swiglu, down projection, scalar and scale; the device
/// products the combine still needs stay alive.
struct SharedStage<'c> {
    gate: Box<[f32]>,
    up: Box<[f32]>,
    hidden: Box<[f32]>,
    down: Box<[f32]>,
    scalar_values: Box<[f32]>,
    scaled_values: Box<[f32]>,
    devices: [DeviceBuffer<'c>; 3],
}
fn shared_hidden_values(ctx: &Context<'_>, w: [&DeviceBuffer<'_>; 2], mixed: &[f32]) -> [Box<[f32]>; 3] {
    let gate = original_project(ctx, w[0], mixed, FF, N);
    let up = original_project(ctx, w[1], mixed, FF, N);
    let g = upload(ctx, &gate).unwrap();
    let u = upload(ctx, &up).unwrap();
    let mut hidden = allocate(ctx, FF).unwrap();
    ctx.moe_swiglu_f32(&g, &u, &mut hidden).unwrap();
    let hidden_values = download(&hidden, FF).unwrap();
    release([g, u, hidden]).unwrap();
    [gate, up, hidden_values]
}
fn shared_stage<'c>(
    ctx: &'c Context<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    x: &DeviceBuffer<'_>,
) -> SharedStage<'c> {
    let [gate, up, hidden] = shared_hidden_values(ctx, [w[0], w[1]], mixed);
    let down = original_project(ctx, w[2], &hidden, N, FF);
    let down_gpu = upload(ctx, &down).unwrap();
    let mut scalar = allocate(ctx, 1).unwrap();
    ctx.moe_shared_scalar_f32_bf16(x, w[3], &mut scalar).unwrap();
    let scalar_values = download(&scalar, 1).unwrap();
    assert!((0.0..=1.0).contains(&scalar_values[0]));
    let mut scaled = allocate(ctx, N).unwrap();
    ctx.moe_shared_scale_f32(&down_gpu, &scalar, &mut scaled).unwrap();
    let scaled_values = download(&scaled, N).unwrap();
    let devices = [down_gpu, scalar, scaled];
    SharedStage { gate, up, hidden, down, scalar_values, scaled_values, devices }
}
/// The original baseline; its combine upload precedes every retained candidate, in router order.
pub(super) fn original(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
) -> Original {
    let x = upload(ctx, mixed).unwrap();
    let (routed_gu, routed_hidden, routed) = routed_originals(ctx, bank, &x);
    let SharedStage { gate, up, hidden, down, scalar_values, scaled_values, devices } = shared_stage(ctx, w, mixed, &x);
    let [down_gpu, scalar, scaled] = devices;
    let parts: Vec<f32> = routed.iter().flat_map(|v| v.iter().copied()).collect();
    let parts = upload(ctx, &parts).unwrap();
    let weights = upload(ctx, &ROUTE).unwrap();
    let mut out = allocate(ctx, N).unwrap();
    ctx.moe_combine_f64(&parts, &weights, &scaled, &mut out).unwrap();
    let combined = download(&out, N).unwrap();
    release([x, down_gpu, scalar, scaled, parts, weights, out]).unwrap();
    Original {
        routed_gu,
        routed_hidden,
        routed,
        gate,
        up,
        hidden,
        down,
        scalar: scalar_values,
        scaled: scaled_values,
        combined,
    }
}
fn routed_stage(i: usize, expected: &Original) -> (Role, &[f32]) {
    let slot = i / 3;
    match i % 3 {
        0 => (Role::RoutedGu(slot, IDS[slot]), &expected.routed_gu[slot]),
        1 => (Role::RoutedHidden(slot, IDS[slot]), &expected.routed_hidden[slot]),
        _ => (Role::RoutedDown(slot, IDS[slot]), &expected.routed[slot]),
    }
}
fn shared_observed<'a>(i: usize, expected: &'a Original, parts: &'a [f32]) -> (Role, &'a [f32]) {
    match i {
        0 => (Role::SharedGate, &expected.gate),
        1 => (Role::SharedUp, &expected.up),
        2 => (Role::SharedHidden, &expected.hidden),
        3 => (Role::SharedDown, &expected.down),
        4 => (Role::Scalar, &expected.scalar),
        5 => (Role::Scaled, &expected.scaled),
        6 => (Role::Packed, parts),
        _ => (Role::Combined, &expected.combined),
    }
}
impl Env<'_> {
    /// Every observed stage of the composed block equals the original baseline, bit for bit.
    pub(super) fn compare_observed(
        &self,
        bank: &DeviceBuffer<'_>,
        w: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
        expected: &Original,
    ) {
        let (weights, route) = (ExpertWeights { bank, shared: w }, SelectedRoute { ids: IDS, weights: ROUTE });
        let (output, observed) = compose_observed(self.ctx, weights, mixed, route, self.failed.clone()).unwrap();
        assert_eq!(observed.len(), 38);
        let parts: Vec<f32> = expected.routed.iter().flat_map(|v| v.iter().copied()).collect();
        let mut words = 0;
        for (i, (role, value)) in observed.iter().enumerate() {
            let (expected_role, original) =
                if i < 30 { routed_stage(i, expected) } else { shared_observed(i - 30, expected, &parts) };
            assert!(*role == expected_role);
            exact(value, original);
            words += value.len();
        }
        assert_eq!(words, 80_001);
        // Also bind the externally returned finite block to the original baseline.
        exact(&output, &expected.combined);
    }
}
pub(super) fn refusal<T>(result: Result<T>, error: Error, ctx: &Context<'_>, charge: usize, count: &Cell<usize>) {
    assert_eq!(result.err(), Some(error));
    assert_eq!(ctx.allocated_bytes(), charge);
    count.set(count.get() + 1);
}

pub(super) fn unchanged(buffer: &DeviceBuffer<'_>, expected: &[u8]) {
    assert_eq!(download_bytes(buffer, expected.len()).unwrap().as_ref(), expected);
}
