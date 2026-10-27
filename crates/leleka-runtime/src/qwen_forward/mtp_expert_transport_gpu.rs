//! New lossless MTP expert transport proof, not an S2 arithmetic requalification.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::super::qsa_index::{allocate, download_bytes, release, upload};
use super::*;
use leleka_cuda_driver::Driver;

const BANK_BYTES: usize = 707_788_800;
const BLOB_BYTES: usize = 1_382_400;
const IDS: [u32; K] = [511, 0, 257, 31, 7, 9, 255, 256, 3, 4];
const ROUTE: [f32; K] = [
    0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625,
];

fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "word{i}");
    }
}
fn bytes<'ctx>(ctx: &'ctx Context<'ctx>, values: &[u8]) -> DeviceBuffer<'ctx> {
    let mut out = ctx.allocate(values.len()).unwrap();
    out.copy_from(values).unwrap();
    out
}
fn bank_fixture() -> Vec<u8> {
    let mut bank = vec![0; BANK_BYTES];
    let palette = [0xe4, 0x39, 0x4e, 0x93];
    for expert in IDS {
        let base = expert as usize * BLOB_BYTES;
        let blob = &mut bank[base..base + BLOB_BYTES];
        for (rows, columns, codes, scales, chunks) in [
            (1280, 640, 0, 1_228_800, 40),
            (2560, 160, 819_200, 1_331_200, 10),
        ] {
            for row in 0..rows {
                for col in 0..columns {
                    blob[codes + row * columns + col] =
                        palette[(expert as usize + row * 3 + col * 5 + col / 8) % 4];
                }
                for chunk in 0..chunks {
                    // Literal half 2^-10, alternating sign with distinct rows.
                    let half = 0x1400u16
                        | if (row + chunk + expert as usize).is_multiple_of(2) {
                            0
                        } else {
                            0x8000
                        };
                    let at = scales + (row * chunks + chunk) * 2;
                    blob[at..at + 2].copy_from_slice(&half.to_le_bytes());
                }
            }
        }
    }
    bank
}
fn matrix(rows: usize, columns: usize, half: u16, seed: usize) -> Vec<u8> {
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
fn scalar_matrix() -> Vec<u8> {
    (0..N)
        .flat_map(|i| {
            let v = ((i % 7) as f32 - 3.) / 1024.;
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
fn original_project(
    ctx: &Context<'_>,
    w: &DeviceBuffer<'_>,
    x: &[f32],
    rows: usize,
    columns: usize,
) -> Box<[f32]> {
    let x = upload(ctx, x).unwrap();
    let mut out = allocate(ctx, rows).unwrap();
    ctx.project_q8_1(
        w,
        &x,
        &mut out,
        ProjectionSpec {
            rows,
            columns,
            kind: ProjectionKind::Dense(DenseFormat::Q8_0),
        },
    )
    .unwrap();
    let result = download(&out, rows).unwrap();
    release([x, out]).unwrap();
    result
}
struct Original {
    routed_gu: Vec<Box<[f32]>>,
    routed_hidden: Vec<Box<[f32]>>,
    routed: Vec<Box<[f32]>>,
    gate: Box<[f32]>,
    up: Box<[f32]>,
    hidden: Box<[f32]>,
    down: Box<[f32]>,
    scalar: Box<[f32]>,
    scaled: Box<[f32]>,
    combined: Box<[f32]>,
}
fn original(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
) -> Original {
    let x = upload(ctx, mixed).unwrap();
    let mut q = ctx.allocate(2720).unwrap();
    let mut scales = allocate(ctx, 80).unwrap();
    ctx.mtp_quantize_scaled_2560(&x, &mut q, &mut scales)
        .unwrap();
    download(&scales, 80).unwrap();
    let mut routed_gu = Vec::new();
    let mut routed_hidden = Vec::new();
    let mut routed = Vec::new();
    for expert in IDS {
        let mut gu = allocate(ctx, 2 * FF).unwrap();
        ctx.mtp_s2_gate_up_full(bank, expert, &q, &scales, &mut gu)
            .unwrap();
        routed_gu.push(download(&gu, 2 * FF).unwrap());
        let mut hidden = allocate(ctx, FF).unwrap();
        ctx.mtp_swiglu_640(&gu, &mut hidden).unwrap();
        routed_hidden.push(download(&hidden, FF).unwrap());
        gu.release().unwrap();
        let mut hq = ctx.allocate(680).unwrap();
        let mut hs = allocate(ctx, 20).unwrap();
        ctx.mtp_quantize_scaled_640(&hidden, &mut hq, &mut hs)
            .unwrap();
        download(&hs, 20).unwrap();
        hidden.release().unwrap();
        let mut down = allocate(ctx, N).unwrap();
        ctx.mtp_s2_down_full(bank, expert, &hq, &hs, &mut down)
            .unwrap();
        routed.push(download(&down, N).unwrap());
        release([hq, hs, down]).unwrap();
    }
    release([q, scales]).unwrap();
    let gate = original_project(ctx, w[0], mixed, FF, N);
    let up = original_project(ctx, w[1], mixed, FF, N);
    let g = upload(ctx, &gate).unwrap();
    let u = upload(ctx, &up).unwrap();
    let mut hidden = allocate(ctx, FF).unwrap();
    ctx.moe_swiglu_f32(&g, &u, &mut hidden).unwrap();
    let hidden_values = download(&hidden, FF).unwrap();
    release([g, u, hidden]).unwrap();
    let down = original_project(ctx, w[2], &hidden_values, N, FF);
    let down_gpu = upload(ctx, &down).unwrap();
    let mut scalar = allocate(ctx, 1).unwrap();
    ctx.moe_shared_scalar_f32_bf16(&x, w[3], &mut scalar)
        .unwrap();
    let scalar_values = download(&scalar, 1).unwrap();
    assert!((0.0..=1.0).contains(&scalar_values[0]));
    let mut scaled = allocate(ctx, N).unwrap();
    ctx.moe_shared_scale_f32(&down_gpu, &scalar, &mut scaled)
        .unwrap();
    let scaled_values = download(&scaled, N).unwrap();
    // This upload baseline precedes every retained candidate, in router order.
    let parts: Vec<f32> = routed.iter().flat_map(|v| v.iter().copied()).collect();
    let parts = upload(ctx, &parts).unwrap();
    let weights = upload(ctx, &ROUTE).unwrap();
    let mut out = allocate(ctx, N).unwrap();
    ctx.moe_combine_f64(&parts, &weights, &scaled, &mut out)
        .unwrap();
    let combined = download(&out, N).unwrap();
    release([x, down_gpu, scalar, scaled, parts, weights, out]).unwrap();
    Original {
        routed_gu,
        routed_hidden,
        routed,
        gate,
        up,
        hidden: hidden_values,
        down,
        scalar: scalar_values,
        scaled: scaled_values,
        combined,
    }
}

fn compare_observed(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    expected: &Original,
    failed: Rc<Cell<bool>>,
) {
    let (output, observed) = compose_observed(ctx, bank, w, mixed, IDS, ROUTE, failed).unwrap();
    assert_eq!(observed.len(), 38);
    let parts: Vec<f32> = expected
        .routed
        .iter()
        .flat_map(|v| v.iter().copied())
        .collect();
    let mut words = 0;
    for (i, (role, value)) in observed.iter().enumerate() {
        if i < 30 {
            let slot = i / 3;
            let (expected_role, original) = match i % 3 {
                0 => (Role::RoutedGu(slot, IDS[slot]), &expected.routed_gu[slot]),
                1 => (
                    Role::RoutedHidden(slot, IDS[slot]),
                    &expected.routed_hidden[slot],
                ),
                _ => (Role::RoutedDown(slot, IDS[slot]), &expected.routed[slot]),
            };
            assert!(*role == expected_role);
            exact(value, original);
        } else {
            let (expected_role, original): (Role, &[f32]) = match i - 30 {
                0 => (Role::SharedGate, &expected.gate),
                1 => (Role::SharedUp, &expected.up),
                2 => (Role::SharedHidden, &expected.hidden),
                3 => (Role::SharedDown, &expected.down),
                4 => (Role::Scalar, &expected.scalar),
                5 => (Role::Scaled, &expected.scaled),
                6 => (Role::Packed, &parts),
                _ => (Role::Combined, &expected.combined),
            };
            assert!(*role == expected_role);
            exact(value, original);
        }
        words += value.len();
    }
    assert_eq!(words, 80_001);
    // Also bind the externally returned finite block to the original baseline.
    exact(&output, &expected.combined);
}

fn refusal<T>(
    result: Result<T>,
    error: Error,
    ctx: &Context<'_>,
    charge: usize,
    count: &Cell<usize>,
) {
    assert_eq!(result.err(), Some(error));
    assert_eq!(ctx.allocated_bytes(), charge);
    count.set(count.get() + 1);
}

fn unchanged(buffer: &DeviceBuffer<'_>, expected: &[u8]) {
    assert_eq!(
        download_bytes(buffer, expected.len()).unwrap().as_ref(),
        expected
    );
}

fn private_owner_guards(
    ctx: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    w: [&DeviceBuffer<'_>; 4],
    mixed: &[f32],
    failed: Rc<Cell<bool>>,
    count: &Cell<usize>,
) {
    let starting = ctx.allocated_bytes();
    let mut t = Transport::new(ctx, failed.clone()).unwrap();
    let mut rival = Transport::new(ctx, failed).unwrap();
    let input = t.upload(mixed).unwrap();
    let mut packed = Packed::new(&mut t, IDS).unwrap();
    let gate = shared_project(&mut t, Role::SharedGate, w[0], input).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        t.validate(&gate, Role::SharedUp),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    refusal(
        rival.validate(&gate, Role::SharedGate),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    t.release(gate.index).unwrap();
    refusal(
        t.validate(&gate, Role::SharedGate),
        Error::IdentityMismatch,
        ctx,
        ctx.allocated_bytes(),
        count,
    );
    let (q, scales) = t.quantize(input, false).unwrap();
    let wrong_slot = routed(&mut t, bank, 1, IDS[1], q, scales).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.pack(&mut t, wrong_slot),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    assert_eq!(packed.next, 0);
    let scaled = shared(&mut t, w, input).unwrap();
    let weights = t.upload(&ROUTE).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.combine(&mut t, weights, &scaled),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    let rival_input = rival.upload(mixed).unwrap();
    let (rq, rs) = rival.quantize(rival_input, false).unwrap();
    let foreign_invocation = routed(&mut rival, bank, 0, IDS[0], rq, rs).unwrap();
    let charge = ctx.allocated_bytes();
    refusal(
        packed.pack(&mut t, foreign_invocation),
        Error::IdentityMismatch,
        ctx,
        charge,
        count,
    );
    assert_eq!(packed.next, 0);
    // Abort both actual partially completed invocations; no detached constructor.
    assert_eq!(
        t.finish::<()>(Err(Error::IdentityMismatch)),
        Err(Error::IdentityMismatch)
    );
    rival.finish(Ok(())).unwrap();
    assert_eq!(ctx.allocated_bytes(), starting);
}

#[test]
#[ignore = "root schedules one new original scaled-S2 MTP expert retained transport proof"]
fn retained_mtp_experts_match_original_s2_shared_and_combine_and_clean_abort() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(1024 * 1024 * 1024).unwrap();
    let failed = Rc::new(Cell::new(false));
    let refusals = Cell::new(0);
    let mut bank_bytes = bank_fixture();
    let mut bank = bytes(&ctx, &bank_bytes);
    let shared_bytes = [
        matrix(FF, N, 0x0c00, 0),
        matrix(FF, N, 0x0c00, 1),
        matrix(N, FF, 0x1c00, 2),
        scalar_matrix(),
    ];
    let shared_buffers = shared_bytes.each_ref().map(|b| bytes(&ctx, b));
    let w = shared_buffers.each_ref();
    let charge = ctx.allocated_bytes();
    assert_eq!(charge, 713_016_320);
    for zero in [false, true] {
        let mixed: Vec<f32> = (0..N)
            .map(|i| {
                if zero {
                    if i % 2 == 0 { -0. } else { 0. }
                } else {
                    ((i % 17) as f32 - 8.) / 2048.
                }
            })
            .collect();
        let expected = original(&ctx, &bank, w, &mixed);
        assert_eq!(ctx.allocated_bytes(), charge);
        // DEV provides test-only observation of actual serving-produced finite
        // witnesses; no unverified host/device pair enters the serving path.
        compare_observed(&ctx, &bank, w, &mixed, &expected, failed.clone());
        assert_eq!(ctx.allocated_bytes(), charge);
        assert!(!failed.get());
        println!(
            "MTP_EXPERT_RETAINED PAIR zero={zero} observed_words=80001 returned_words=2560 unique_words=54401"
        );
    }
    let mixed = vec![0.125 / 64.; N];
    refusal(
        compose(&ctx, &bank, w, &mixed[..N - 1], IDS, ROUTE, failed.clone()),
        Error::InvalidDimension,
        &ctx,
        charge,
        &refusals,
    );
    let mut bad_mixed = mixed.clone();
    bad_mixed[N - 1] = f32::NAN;
    refusal(
        compose(&ctx, &bank, w, &bad_mixed, IDS, ROUTE, failed.clone()),
        Error::NonFinite,
        &ctx,
        charge,
        &refusals,
    );
    for (slot, id) in [(K - 1, 512), (K - 1, IDS[0])] {
        let mut bad = IDS;
        bad[slot] = id;
        refusal(
            compose(&ctx, &bank, w, &mixed, bad, ROUTE, failed.clone()),
            Error::InvalidExpert,
            &ctx,
            charge,
            &refusals,
        );
    }
    for value in [f32::NAN, -0.01, 1.01] {
        let mut bad = ROUTE;
        bad[K - 1] = value;
        refusal(
            compose(&ctx, &bank, w, &mixed, IDS, bad, failed.clone()),
            Error::NonFinite,
            &ctx,
            charge,
            &refusals,
        );
    }
    let malformed = bytes(&ctx, &[0; 4]);
    let with_bad = ctx.allocated_bytes();
    refusal(
        compose(&ctx, &malformed, w, &mixed, IDS, ROUTE, failed.clone()),
        Error::InvalidDimension,
        &ctx,
        with_bad,
        &refusals,
    );
    let mut bad_w = w;
    bad_w[0] = &malformed;
    refusal(
        compose(&ctx, &bank, bad_w, &mixed, IDS, ROUTE, failed.clone()),
        Error::InvalidDimension,
        &ctx,
        with_bad,
        &refusals,
    );
    malformed.release().unwrap();
    // Last routed expert's last Down scale refuses after earlier slots copied;
    // failure must discard the invocation's partial actual packed destination.
    let last = IDS[K - 1] as usize * BLOB_BYTES + 1_331_200 + (N * 10 - 1) * 2;
    let old = [bank_bytes[last], bank_bytes[last + 1]];
    bank_bytes[last..last + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    bank.copy_from(&bank_bytes).unwrap();
    refusal(
        compose(&ctx, &bank, w, &mixed, IDS, ROUTE, failed.clone()),
        Error::NonFinite,
        &ctx,
        charge,
        &refusals,
    );
    bank_bytes[last..last + 2].copy_from_slice(&old);
    bank.copy_from(&bank_bytes).unwrap();
    let mut bad_down = shared_bytes[2].clone();
    let end = bad_down.len();
    bad_down[end - 34..end - 32].copy_from_slice(&0x7c00u16.to_le_bytes());
    let bad = bytes(&ctx, &bad_down);
    let mut bad_w = w;
    bad_w[2] = &bad;
    let with_bad = ctx.allocated_bytes();
    refusal(
        compose(&ctx, &bank, bad_w, &mixed, IDS, ROUTE, failed.clone()),
        Error::NonFinite,
        &ctx,
        with_bad,
        &refusals,
    );
    bad.release().unwrap();
    let mut bad_scalar = shared_bytes[3].clone();
    let end = bad_scalar.len();
    bad_scalar[end - 2..].copy_from_slice(&0x7fc0u16.to_le_bytes());
    let bad = bytes(&ctx, &bad_scalar);
    let mut bad_w = w;
    bad_w[3] = &bad;
    let with_bad = ctx.allocated_bytes();
    refusal(
        compose(&ctx, &bank, bad_w, &mixed, IDS, ROUTE, failed.clone()),
        Error::NonFinite,
        &ctx,
        with_bad,
        &refusals,
    );
    bad.release().unwrap();
    assert!(!failed.get());
    private_owner_guards(&ctx, &bank, w, &mixed, failed.clone(), &refusals);
    assert_eq!(ctx.allocated_bytes(), charge);
    let foreign = device.create_context(144 * 1024 * 1024).unwrap();
    refusal(
        compose(
            &foreign,
            &bank,
            w,
            &mixed,
            IDS,
            ROUTE,
            Rc::new(Cell::new(false)),
        ),
        Error::IdentityMismatch,
        &foreign,
        0,
        &refusals,
    );
    foreign.close().unwrap();
    let low = device.create_context(DEVICE_PEAK - 1).unwrap();
    refusal(
        compose(
            &low,
            &bank,
            w,
            &mixed,
            IDS,
            ROUTE,
            Rc::new(Cell::new(false)),
        ),
        Error::InputAllocation,
        &low,
        0,
        &refusals,
    );
    low.close().unwrap();
    unchanged(&bank, &bank_bytes);
    for (buffer, expected) in shared_buffers.iter().zip(&shared_bytes) {
        unchanged(buffer, expected);
    }
    failed.set(true); // Explicit shared policy, not physical CUDA fault injection.
    refusal(
        compose(&ctx, &bank, w, &mixed, IDS, ROUTE, failed.clone()),
        Error::CudaExecution,
        &ctx,
        charge,
        &refusals,
    );
    for buffer in shared_buffers {
        buffer.release().unwrap();
    }
    bank.release().unwrap();
    assert!(failed.get());
    assert_eq!(ctx.allocated_bytes(), 0);
    assert_eq!(refusals.get(), 21);
    ctx.synchronize().unwrap();
    ctx.close().unwrap();
    println!(
        "MTP_EXPERT_RETAINED COMPLETE finite_cases=2 exact_words=165122 unique_words=108802 refusals={} abort_cleanup=2 allocated=0",
        refusals.get()
    );
}
