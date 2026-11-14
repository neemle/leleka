//! Synthetic numerical storage proof only; no model binding or source product is fabricated.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::{
    Bf16ProjectionShape, BindingIdentity, Cell, Context, DeviceBuffer, EXTENTS, Error, GrRole, MATRIX_BYTES, RESERVE,
    ROUTER_BYTES, Rc, RefMut, ResidualReady, Result, RouterBuffers, TokenLayer, map_driver_error, validate_activation,
    validate_logits,
};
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

/// What closing a set of contexts observed: whether each synchronized, how many bytes it still held, whether it closed.
struct Teardown<const N: usize> {
    synchronized: [bool; N],
    allocated: [usize; N],
    closed: [bool; N],
}
impl<const N: usize> Teardown<N> {
    /// Synchronize every context, read every allocation, then close every context, in that order.
    fn of(contexts: [Context<'_>; N]) -> Self {
        let synchronized = contexts.each_ref().map(|context| context.synchronize().is_ok());
        let allocated = contexts.each_ref().map(|context| context.allocated_bytes());
        let closed = contexts.map(|context| context.close().is_ok());
        Self { synchronized, allocated, closed }
    }
    fn healthy(&self) -> bool {
        self.synchronized.iter().chain(&self.closed).all(|&ok| ok)
    }
}

/// A context one byte below the scratch need refuses with an input allocation error and keeps nothing.
fn refuse_small_budget(context: Context<'_>, report: &mut Report) -> Teardown<1> {
    let before = context.allocated_bytes();
    let small = RouterBuffers::new(&context, Rc::new(Cell::new(false)));
    report.guard(matches!(small, Err(Error::InputAllocation)));
    drop(small);
    report.guard(context.allocated_bytes() == before);
    Teardown::of([context])
}

fn assert_report(report: &Report) {
    println!(
        "ROUTER_SCRATCH_COMPLETE cases={} logits_words={} ids={} weights={} differences={} guards={} \
         failed_guards={} resets={} ties={} allocated=0 component_only=true",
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
    let foreign_context = device.create_context(16 * 1024 * 1024).expect("foreign numeric context");
    let small_context = device.create_context(RESERVE + ROUTER_BYTES - 1).expect("budget refusal context");
    let mut report = Report::default();
    let small = refuse_small_budget(small_context, &mut report);
    let operation = catch_unwind(AssertUnwindSafe(|| numeric(&context, &foreign_context, &mut report)));
    let both = Teardown::of([context, foreign_context]);
    match operation {
        Err(panic) => resume_unwind(panic),
        Ok(Err(error)) => panic!("original-first router operation refused: {error:?}"),
        Ok(Ok(())) => {}
    }
    assert!(small.healthy() && both.healthy());
    assert_eq!((small.allocated[0], both.allocated[0], both.allocated[1]), (0, 0, 0));
    assert_report(&report);
}

#[path = "router_scratch_gpu/report.rs"]
mod report;
#[allow(unused_imports)]
use report::activation;
#[allow(unused_imports)]
use report::candidate;
#[allow(unused_imports)]
use report::close_all;
#[allow(unused_imports)]
use report::finish;
#[allow(unused_imports)]
use report::float_bytes;
#[allow(unused_imports)]
use report::healthy;
#[allow(unused_imports)]
use report::matrix_bytes;
#[allow(unused_imports)]
use report::original;
#[allow(unused_imports)]
use report::original_project;
#[allow(unused_imports)]
use report::original_route;
#[allow(unused_imports)]
use report::snapshot;
#[allow(unused_imports)]
use report::valid_product;
#[path = "router_scratch_gpu/valid_reset.rs"]
mod valid_reset;
#[allow(unused_imports)]
use valid_reset::numeric;
#[allow(unused_imports)]
use valid_reset::valid_reset;
