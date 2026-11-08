//! One changed transport boundary. Synthetic packed weights are component data;
//! this fixture mints no model, route, transaction, or cache provenance.
use super::*;
use crate::{Device, Driver, Q5KProjectionShape, Q6KProjectionShape};
use std::panic::{AssertUnwindSafe, catch_unwind};

const ENABLE: &str = "LELEKA_STRA172_RUN_SHARED_TAIL";
const PRODUCT_WORDS: usize = 9_601;
const GU: [SharedGuKind; 4] = [SharedGuKind::Q4K, SharedGuKind::Q5K, SharedGuKind::Q6K, SharedGuKind::Iq4Xs];
const DOWN: [SharedDownKind; 2] = [SharedDownKind::Q8_0, SharedDownKind::Iq4Nl];

#[derive(Default, Debug)]
struct Report {
    cases: usize,
    words: usize,
    differences: usize,
    guards: usize,
    faults: usize,
    resets: usize,
    witness_errors: usize,
}
struct Oracle {
    products: Vec<Vec<u8>>,
    refusal: Option<(SharedTailRefusal, &'static str)>,
}
// A duplicate handle exists only inside the admission probe. Restore it on
// ordinary return AND unwind before the real DeviceBuffer destructor can run.
struct RestoreHandle<'a, 'c> {
    buffer: &'a mut DeviceBuffer<'c>,
    saved: Option<ffi::BufferHandle>,
}

/// What draining the two contexts after a run reported.
struct Drained {
    sync: Result<()>,
    foreign_sync: Result<()>,
    allocated: usize,
    foreign_allocated: usize,
    close: Result<()>,
    foreign_close: Result<()>,
}
impl Drained {
    /// Attempt both context drains and destructions before any numerical, admission or caught-panic assertion.
    fn drain(context: Context<'_>, foreign: Context<'_>) -> Self {
        let sync = context.synchronize();
        let foreign_sync = foreign.synchronize();
        let allocated = context.allocated_bytes();
        let foreign_allocated = foreign.allocated_bytes();
        let close = context.close();
        let foreign_close = foreign.close();
        Self { sync, foreign_sync, allocated, foreign_allocated, close, foreign_close }
    }
    fn all_ok(&self) -> bool {
        self.sync.is_ok() && self.close.is_ok() && self.foreign_sync.is_ok() && self.foreign_close.is_ok()
    }
}
/// A context with a budget one byte short of the workspace refuses it: whether it did, and was left empty and closed.
fn budget_refusal(device: &Device<'_>) -> (bool, bool, Result<()>) {
    let tiny = device.create_context(TOTAL + RESERVE - 1).expect("budget refusal context");
    let budget_refused = matches!(tiny.shared_expert_workspace(), Err(Error::BudgetExceeded));
    let tiny_empty = tiny.allocated_bytes() == 0;
    (budget_refused, tiny_empty, tiny.close())
}
fn print_report(report: &Report, budget_refused: bool, drained: &Drained) {
    eprintln!(
        "SHARED_TAIL_COMPONENT cases={} compared_words={} different_words={} ordered_faults={} valid_resets={} \
         admission_guards={} witness_errors={} allocated={}/{} component_only=true",
        report.cases,
        report.words,
        report.differences,
        report.faults,
        report.resets,
        report.guards + usize::from(budget_refused),
        report.witness_errors,
        drained.allocated,
        drained.foreign_allocated
    );
}
#[test]
#[ignore = "Root-only one new queued shared-tail original-FIRST component boundary"]
fn original_first_shared_tail_all_products_status_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().expect("actual CUDA driver");
    let device = driver.device(0).expect("device");
    let foreign = device.create_context(1024 * 1024).expect("foreign context");
    let (budget_refused, tiny_empty, tiny_close) = budget_refusal(&device);
    let context = device.create_context(160 * 1024 * 1024).expect("bounded reserved context");
    let result = catch_unwind(AssertUnwindSafe(|| run(&context, &foreign)));
    // All run-local owners, including the workspace and RAII alias guard, have
    // already closed or unwound.
    let drained = Drained::drain(context, foreign);
    let report = match result {
        Ok(Ok(report)) => report,
        Ok(Err(error)) => panic!(
            "shared-tail operation: {error:?}; cleanup {:?}/{:?}/{:?}/{:?}; allocated {}/{}",
            drained.sync,
            drained.close,
            drained.foreign_sync,
            drained.foreign_close,
            drained.allocated,
            drained.foreign_allocated
        ),
        Err(panic) => std::panic::resume_unwind(panic),
    };
    print_report(&report, budget_refused, &drained);
    assert!(budget_refused && tiny_empty && tiny_close.is_ok());
    assert!(drained.all_ok());
    assert_eq!((drained.allocated, drained.foreign_allocated), (0, 0));
    assert_totals(&report);
}
fn assert_totals(report: &Report) {
    assert_eq!(report.cases, 8);
    assert_eq!(report.words, 42 * PRODUCT_WORDS);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!((report.guards, report.faults, report.resets), (9, 10, 10));
}

#[path = "qwen_shared_tail_gpu/read_fn.rs"]
mod read_fn;
#[allow(unused_imports)]
use read_fn::down_payload;
#[allow(unused_imports)]
use read_fn::f32_bytes;
#[allow(unused_imports)]
use read_fn::finite;
#[allow(unused_imports)]
use read_fn::gu_payload;
#[allow(unused_imports)]
use read_fn::input;
#[allow(unused_imports)]
use read_fn::original_projection;
#[allow(unused_imports)]
use read_fn::packet;
#[allow(unused_imports)]
use read_fn::read;
#[allow(unused_imports)]
use read_fn::scalar_weights;
#[allow(unused_imports)]
use read_fn::weights;
#[path = "qwen_shared_tail_gpu/original_fn.rs"]
mod original_fn;
#[allow(unused_imports)]
use original_fn::compare;
#[allow(unused_imports)]
use original_fn::original;
#[allow(unused_imports)]
use original_fn::{ComposeCase, ProjectionKinds};
#[path = "qwen_shared_tail_gpu/guard_probe_fn.rs"]
mod guard_probe_fn;
#[allow(unused_imports)]
use guard_probe_fn::guard_probe;
#[allow(unused_imports)]
use guard_probe_fn::run;
