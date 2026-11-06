//! Changed input transport only. Original scalar calls finish FIRST.
//! Synthetic weights do not certify a binding, frame, KV or model publication.
use super::*;
use crate::{Device, Driver};
const ENABLE: &str = "LELEKA_STRA172_RUN_MTP_INPUT_PREFIX";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    differences: usize,
    guards: usize,
    refusals: usize,
    numeric: usize,
    witness_errors: usize,
}
#[derive(Debug, PartialEq, Eq)]
struct Numeric {
    error: MtpInputRefusal,
    stage: &'static str,
}
type Observed = std::result::Result<Vec<Vec<u8>>, Numeric>;
#[test]
#[ignore = "Root schedules the changed admitted-prefix transport only"]
fn original_first_mtp_input_prefix_products_status_order_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let (context, foreign, budget) = open_contexts(&device);
    let operation = (|| {
        let mut report = run(&context, &foreign)?;
        refuse(budget.mtp_input_workspace(), Error::BudgetExceeded, &mut report)?;
        Ok(report)
    })();
    let allocated = [context.allocated_bytes(), foreign.allocated_bytes(), budget.allocated_bytes()];
    let poisoned = context.is_poisoned() || foreign.is_poisoned() || budget.is_poisoned();
    let cleanup = combine(combine(context.close(), foreign.close()), budget.close());
    let report = combine(operation, cleanup).expect("MTP input fixture and all Context cleanup");
    check_report(&report, allocated, poisoned);
    eprintln!("MTP-INPUT-PREFIX {report:?}; device_bytes={TOTAL}; statuses=13; cleanup=0; component_only=true");
}
/// The working, the foreign and the one-byte-short budget contexts; an earlier one is closed if a later fails.
fn open_contexts<'d>(device: &Device<'d>) -> (Context<'d>, Context<'d>, Context<'d>) {
    let context = device.create_context(256 * 1024 * 1024).expect("Context");
    let foreign = match device.create_context(1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign {primary:?}; cleanup={cleanup:?}");
        }
    };
    let budget = match device.create_context(TOTAL + RESERVE - 1) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = combine(context.close(), foreign.close());
            panic!("budget {primary:?}; cleanup={cleanup:?}");
        }
    };
    (context, foreign, budget)
}
fn check_report(report: &Report, allocated: [usize; 3], poisoned: bool) {
    assert_eq!(allocated, [0; 3]);
    assert!(!poisoned);
    assert_eq!(report.products, 80);
    assert_eq!(report.words, 358400);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!(report.numeric, 6);
    assert_eq!(report.guards, report.refusals);
}
#[path = "mtp_input_workspace_gpu/bytes_fn.rs"]
mod bytes_fn;
#[allow(unused_imports)]
use bytes_fn::bytes;
#[allow(unused_imports)]
use bytes_fn::compare;
#[allow(unused_imports)]
use bytes_fn::finite_case;
#[allow(unused_imports)]
use bytes_fn::full_finite;
#[allow(unused_imports)]
use bytes_fn::inputs;
#[allow(unused_imports)]
use bytes_fn::original;
#[allow(unused_imports)]
use bytes_fn::queue;
#[allow(unused_imports)]
use bytes_fn::raw;
#[allow(unused_imports)]
use bytes_fn::read;
#[allow(unused_imports)]
use bytes_fn::refuse;
#[allow(unused_imports)]
use bytes_fn::upload;
#[path = "mtp_input_workspace_gpu/numeric_case_fn.rs"]
mod numeric_case_fn;
#[allow(unused_imports)]
use numeric_case_fn::numeric_case;
#[allow(unused_imports)]
use numeric_case_fn::run;
