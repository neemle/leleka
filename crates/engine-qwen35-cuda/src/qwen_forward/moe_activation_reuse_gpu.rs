//! New retained Gate/Up lifecycle proof through actual projection/SwiGLU/Down.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    Context, DenseFormat, DeviceBuffer, DriverError, Error, FF, MatrixDims, MoeMatrixKind, N, ProjectionKind,
    ProjectionSpec, Result, RoutedFormat, download_f32, driver_error, finish_cached_mlp, launch_projection,
    project_retained_gate_up, upload_bytes, upload_f32,
};
use leleka_cuda_driver::Driver;
use std::cell::Cell;

#[test]
#[ignore = "root schedules one changed retained-MoE component proof"]
fn retained_gate_up_matches_legacy_chain_and_closes_failed_candidates() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    former_fixture_domain_refusal(&context);
    for (kind, routed) in [
        (MoeMatrixKind::Iq3Xxs, true),
        (MoeMatrixKind::Iq3S, true),
        (MoeMatrixKind::Iq2S, true),
        (MoeMatrixKind::RoutedIq4Xs, true),
        (MoeMatrixKind::Q4K, false),
        (MoeMatrixKind::Q5K, false),
        (MoeMatrixKind::Q6K, false),
        (MoeMatrixKind::DenseIq4Xs, false),
    ] {
        for zero in [false, true] {
            format_case(&context, kind, routed, zero);
        }
    }
    saturation_and_refusals(&context);
    small_context_refusals(&device);
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    println!(
        "MOE_RETAINED COMPLETE paired_words=54400 finite_cases=17 original_refusal_cases=6 \
         domain_diagnostic_refusals=1 allocated=0"
    );
}

// Budgets too small for the Down pair or the Gate/Up projection refuse before any kernel runs.
fn small_context_refusals(device: &leleka_cuda_driver::Device<'_>) {
    let small = device.create_context(2 * FF * 4).unwrap();
    assert_eq!(
        finish_cached_mlp(&small, raw(&small, &[0.25; FF]), raw(&small, &[0.5; FF]), |_| panic!(
            "budget must refuse before Down"
        ))
        .err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    let small = device.create_context(FF * 4 - 1).unwrap();
    assert_eq!(
        project_retained_gate_up(&small, |_| panic!("budget must refuse before projection")).err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}

#[path = "moe_activation_reuse_gpu/encoded.rs"]
mod encoded;
#[allow(unused_imports)]
use encoded::bounded_gate_up;
#[allow(unused_imports)]
use encoded::compare_mlp;
#[allow(unused_imports)]
use encoded::down;
#[allow(unused_imports)]
use encoded::down_projection;
#[allow(unused_imports)]
use encoded::encoded;
#[allow(unused_imports)]
use encoded::exact;
#[allow(unused_imports)]
use encoded::format_case;
#[allow(unused_imports)]
use encoded::raw;
#[path = "moe_activation_reuse_gpu/former_fixture_domain_refusal.rs"]
mod former_fixture_domain_refusal;
#[allow(unused_imports)]
use former_fixture_domain_refusal::former_fixture_domain_refusal;
#[allow(unused_imports)]
use former_fixture_domain_refusal::saturation_and_refusals;
