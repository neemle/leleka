//! New queue component only. Original synchronized pipeline completes FIRST.
//! Does not fabricate binding/slot/row/commit or inject transport failures.
use super::*;
use crate::{Device, Driver};
const ENABLE: &str = "LELEKA_STRA169_RUN_ROUTED_RESIDENT_QUEUE";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    differences: usize,
    guards: usize,
    faults: usize,
    errors: usize,
}
/// A context one charge short refuses the queue and stays empty: whether it refused, and what it held.
fn tiny_refusal(device: &Device<'_>) -> (bool, usize) {
    let tiny = device.create_context(CHARGE - 1).expect("tiny Context");
    let refusal = tiny.routed_resident_queue();
    let refused = matches!(&refusal, Err(Error::BudgetExceeded));
    drop(refusal);
    let allocated = tiny.allocated_bytes();
    let close = tiny.close();
    close.expect("tiny close");
    (refused, allocated)
}
#[test]
#[ignore = "Root sole new resident queue original-first component gate"]
fn original_first_routed_resident_pipeline_all_products_refusals_reset_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(16 * 1024 * 1024).expect("bounded Context");
    let foreign = match device.create_context(16 * 1024 * 1024) {
        Ok(v) => v,
        Err(e) => {
            let _ = context.close();
            panic!("foreign Context {e:?}");
        }
    };
    let result = run(&context, &foreign);
    let left = [context.allocated_bytes(), foreign.allocated_bytes()];
    let closes = [context.close(), foreign.close()];
    // Every actual Context has been closed before numerical assertions.
    for close in closes {
        close.expect("closed Context");
    }
    assert_eq!(left, [0, 0]);
    let report = result.expect("queue numerical corpus");
    assert_eq!(report.errors, 0, "{report:?}");
    assert_eq!(report.differences, 0, "{report:?}");
    assert!(report.words > 4_000_000 && report.guards > 0 && report.faults == 4);
    let (refused, allocated) = tiny_refusal(&device);
    assert!(refused);
    assert_eq!(allocated, 0);
    eprintln!("ROUTED-RESIDENT-QUEUE {report:?}");
}

#[path = "routed_resident_queue_gpu/upload_fn.rs"]
mod upload_fn;
#[allow(unused_imports)]
use upload_fn::activation;
#[allow(unused_imports)]
use upload_fn::compare;
#[allow(unused_imports)]
use upload_fn::finite;
#[allow(unused_imports)]
use upload_fn::original;
#[allow(unused_imports)]
use upload_fn::pair;
#[allow(unused_imports)]
use upload_fn::read;
#[allow(unused_imports)]
use upload_fn::upload;
#[allow(unused_imports)]
use upload_fn::view;
#[allow(unused_imports)]
use upload_fn::weights;
#[path = "routed_resident_queue_gpu/queue_cases.rs"]
mod queue_cases;
#[allow(unused_imports)]
use queue_cases::{CaseSpec, QueueProof, case};
#[path = "routed_resident_queue_gpu/run_fn.rs"]
mod run_fn;
#[allow(unused_imports)]
use run_fn::run;
