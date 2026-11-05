//! Synthetic numerical storage proof only; no model binding or source product is fabricated.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use leleka_cuda_driver::Driver;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

const BUDGET: usize = 160 * 1024 * 1024;
const ENABLE: &str = "LELEKA_STRA169_RUN_ROUTER_SCRATCH";

#[derive(Default)]
struct Report {
    cases: usize,
    logits_words: usize,
    weight_words: usize,
    ids: usize,
    differences: usize,
    guards: usize,
    failed_guards: usize,
    resets: usize,
    ties: usize,
}

#[test]
#[ignore]
fn original_first_fixed_router_all_logits_routes_repeat_reset_and_cleanup() {
    if std::env::var(ENABLE).as_deref() != Ok("yes") {
        println!("SKIP: {ENABLE}=yes required");
        return;
    }
    let driver = Driver::load().expect("actual CUDA driver");
    let device = driver.device(0).expect("actual CUDA device");
    let context = device.create_context(BUDGET).expect("main numeric context");
    let foreign_context = device
        .create_context(16 * 1024 * 1024)
        .expect("foreign numeric context");
    let small_context = device
        .create_context(RESERVE + ROUTER_BYTES - 1)
        .expect("budget refusal context");
    let mut report = Report::default();
    let small_before = small_context.allocated_bytes();
    let small = RouterBuffers::new(&small_context, Rc::new(Cell::new(false)));
    report.guard(matches!(small, Err(Error::InputAllocation)));
    drop(small);
    report.guard(small_context.allocated_bytes() == small_before);
    let small_sync = small_context.synchronize();
    let small_allocated = small_context.allocated_bytes();
    let small_close = small_context.close();
    let operation = catch_unwind(AssertUnwindSafe(|| {
        numeric(&context, &foreign_context, &mut report)
    }));
    let main_sync = context.synchronize();
    let foreign_sync = foreign_context.synchronize();
    let main_allocated = context.allocated_bytes();
    let foreign_allocated = foreign_context.allocated_bytes();
    let main_close = context.close();
    let foreign_close = foreign_context.close();
    match operation {
        Err(panic) => resume_unwind(panic),
        Ok(Err(error)) => panic!("original-first router operation refused: {error:?}"),
        Ok(Ok(())) => {}
    }
    assert!(
        small_sync.is_ok()
            && small_close.is_ok()
            && main_sync.is_ok()
            && foreign_sync.is_ok()
            && main_close.is_ok()
            && foreign_close.is_ok()
    );
    assert_eq!(
        (small_allocated, main_allocated, foreign_allocated),
        (0, 0, 0)
    );
    println!(
        "ROUTER_SCRATCH_COMPLETE cases={} logits_words={} ids={} weights={} differences={} guards={} failed_guards={} resets={} ties={} allocated=0 component_only=true",
        report.cases,
        report.logits_words,
        report.ids,
        report.weight_words,
        report.differences,
        report.guards,
        report.failed_guards,
        report.resets,
        report.ties
    );
    assert_eq!(report.differences, 0);
    assert_eq!(report.failed_guards, 0);
    assert_eq!(report.cases, 17);
    assert_eq!(report.resets, 11);
    assert_eq!(report.ties, 1);
}

#[path = "router_scratch_gpu/impl_report.rs"]
mod impl_report;
#[allow(unused_imports)]
use impl_report::valid_product;
#[allow(unused_imports)]
use impl_report::float_bytes;
#[allow(unused_imports)]
use impl_report::close_all;
#[allow(unused_imports)]
use impl_report::finish;
#[allow(unused_imports)]
use impl_report::original_project;
#[allow(unused_imports)]
use impl_report::original_route;
#[allow(unused_imports)]
use impl_report::original;
#[allow(unused_imports)]
use impl_report::candidate;
#[allow(unused_imports)]
use impl_report::snapshot;
#[allow(unused_imports)]
use impl_report::matrix_bytes;
#[allow(unused_imports)]
use impl_report::activation;
#[allow(unused_imports)]
use impl_report::healthy;
#[path = "router_scratch_gpu/valid_reset_fn.rs"]
mod valid_reset_fn;
#[allow(unused_imports)]
use valid_reset_fn::valid_reset;
#[allow(unused_imports)]
use valid_reset_fn::numeric;
