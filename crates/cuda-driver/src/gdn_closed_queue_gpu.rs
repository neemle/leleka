//! Changed GDN row transport only. The original scalar calls finish FIRST for
//! every comparison. Synthetic data does not certify a binding, row, layer or
//! model publication; it proves queued bytes, ordered refusal and cleanup.
use super::*;
use crate::Driver;

const ENABLE: &str = "LELEKA_STRA169_RUN_GDN_ROW_QUEUE";
const CHANNELS: usize = 10_240;
const HISTORY: usize = 30_720;
const STATE: usize = 786_432;
const VALUES: usize = 6_144;
const EPSILON: f32 = 1e-6;

#[derive(Default, Debug)]
struct Report {
    words: usize,
    differences: usize,
    refusals: usize,
    guards: usize,
    rows: usize,
}

/// One complete row of inputs and outputs, all whole real owners.
struct Row<'a> {
    history: DeviceBuffer<'a>,
    qkv: DeviceBuffer<'a>,
    weights: DeviceBuffer<'a>,
    alpha: DeviceBuffer<'a>,
    beta_raw: DeviceBuffer<'a>,
    dt: DeviceBuffer<'a>,
    a: DeviceBuffer<'a>,
    gamma: DeviceBuffer<'a>,
    z: DeviceBuffer<'a>,
    state: DeviceBuffer<'a>,
    next_history: DeviceBuffer<'a>,
    raw: DeviceBuffer<'a>,
    h: DeviceBuffer<'a>,
    qk: DeviceBuffer<'a>,
    sigmoid: DeviceBuffer<'a>,
    gate: DeviceBuffer<'a>,
    next_state: DeviceBuffer<'a>,
    readout: DeviceBuffer<'a>,
    normalized: DeviceBuffer<'a>,
}
#[derive(Clone, Copy, Default)]
struct Poison {
    alpha: bool,
    conv_weights: bool,
    state: bool,
    z: bool,
}

#[test]
#[ignore = "Root-only changed GDN row queue proof: exact scalar equivalence, ordered refusal, cleanup"]
fn queued_gdn_row_matches_scalar_calls_orders_refusals_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign = device.create_context(64 * 1024 * 1024).unwrap();
    let mut report = Report::default();
    let result = scenarios::run(&context, &foreign, &mut report);
    let allocated = (context.allocated_bytes(), foreign.allocated_bytes());
    let closes = (context.close(), foreign.close());
    result.expect("completed changed GDN row queue proof");
    assert!(closes.0.is_ok() && closes.1.is_ok());
    assert_eq!(allocated, (0, 0));
    assert_eq!(report.differences, 0, "{report:?}");
    // 3 + 5 clean rows after refusals + 1 final + per column group (12 clean_pair-or-columns).
    assert_eq!(report.rows, 9 + 4 * (2 + 1));
    println!(
        "GDN_ROW_QUEUE PASS rows={} exact_words={} refusals={} guards={} allocated0=true",
        report.rows, report.words, report.refusals, report.guards
    );
}

#[path = "gdn_closed_queue_gpu/bytes_fn.rs"]
mod bytes_fn;
#[path = "gdn_closed_queue_gpu/scenarios.rs"]
mod scenarios;
#[allow(unused_imports)]
use bytes_fn::blank;
#[allow(unused_imports)]
use bytes_fn::bytes;
#[allow(unused_imports)]
use bytes_fn::column_image;
#[allow(unused_imports)]
use bytes_fn::pattern;
#[allow(unused_imports)]
use bytes_fn::queued;
#[allow(unused_imports)]
use bytes_fn::queued_columns;
#[allow(unused_imports)]
use bytes_fn::read;
#[allow(unused_imports)]
use bytes_fn::scalar;
#[allow(unused_imports)]
use bytes_fn::upload;
#[path = "gdn_closed_queue_gpu/columns_pair_cases.rs"]
mod columns_pair_cases;
#[allow(unused_imports)]
use columns_pair_cases::clean_pair;
#[allow(unused_imports)]
use columns_pair_cases::compare;
#[allow(unused_imports)]
use columns_pair_cases::refusal_case;
#[allow(unused_imports)]
use columns_pair_cases::refuse;
#[allow(unused_imports)]
use columns_pair_cases::{ColumnsCase, ColumnsPoison, columns_pair};
