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

#[path = "mtp_expert_transport_gpu/exact_fn.rs"]
mod exact_fn;
#[allow(unused_imports)]
use exact_fn::exact;
#[allow(unused_imports)]
use exact_fn::bytes;
#[allow(unused_imports)]
use exact_fn::bank_fixture;
#[allow(unused_imports)]
use exact_fn::matrix;
#[allow(unused_imports)]
use exact_fn::scalar_matrix;
#[allow(unused_imports)]
use exact_fn::original_project;
#[allow(unused_imports)]
use exact_fn::original;
#[allow(unused_imports)]
use exact_fn::compare_observed;
#[allow(unused_imports)]
use exact_fn::refusal;
#[allow(unused_imports)]
use exact_fn::unchanged;
#[path = "mtp_expert_transport_gpu/private_owner_guards_fn.rs"]
mod private_owner_guards_fn;
#[allow(unused_imports)]
use private_owner_guards_fn::private_owner_guards;
