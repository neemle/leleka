//! Root-only ignored smoke of the Strata-prefill MoE router / shared-expert program. It proves transport, order,
//! geometry, refusal and cleanup of the new program with synthetic data and a host-side stand-in for the closed
//! cuBLAS adapter. It is NOT the Original17 prefill numerical gate: tensors produced by the real adapter and the
//! captured prompt-path references are compared by that separate gate.
use super::*;
use crate::Driver;
use std::cell::{Cell, RefCell};

const ENABLE: &str = "LELEKA_STRA169_RUN_MOE_PREFILL_BATCH";
const Q8_0_BLOCK: usize = 34;

// ---------------------------------------------------------------- host stand-in for the cuBLAS adapter
#[derive(Default, Clone, Copy)]
struct Poison {
    logits: bool,
    sg: bool,
    dm: bool,
}
#[derive(Default)]
struct Captured {
    scratch: Vec<(usize, Vec<u16>)>, // (rows, FP16 matrix prefix) of every f16 call
    x: Vec<(usize, Vec<u8>)>,        // (depth, activation bytes) of every call
    y: Vec<(usize, Vec<f32>)>,       // (rows, result words) of every call
}
struct HostGemm {
    poison: Poison,
    captured: RefCell<Captured>,
    calls: Cell<usize>,
}

struct Images<'a> {
    mixed: DeviceBuffer<'a>,
    mixed_h: DeviceBuffer<'a>,
    mixed_bf: DeviceBuffer<'a>,
    mixed_bf_lo: DeviceBuffer<'a>,
}
struct Routing<'a> {
    router_w: DeviceBuffer<'a>,
    logits: DeviceBuffer<'a>,
    ids: DeviceBuffer<'a>,
    weights: DeviceBuffer<'a>,
}
struct Experts<'a> {
    gate_w: DeviceBuffer<'a>,
    up_w: DeviceBuffer<'a>,
    down_w: DeviceBuffer<'a>,
    scalar_w: DeviceBuffer<'a>,
    scratch: DeviceBuffer<'a>,
}
struct Products<'a> {
    sgate: DeviceBuffer<'a>,
    sup: DeviceBuffer<'a>,
    sh_h: DeviceBuffer<'a>,
    shared: DeviceBuffer<'a>,
    sg: DeviceBuffer<'a>,
    dm: DeviceBuffer<'a>,
    bo: DeviceBuffer<'a>,
}
struct Fixture<'a> {
    images: Images<'a>,
    routing: Routing<'a>,
    experts: Experts<'a>,
    products: Products<'a>,
    host_mixed: Vec<f32>,
    host_dm: Vec<f32>,
}

#[test]
#[ignore = "Root-only GPU qualification; never run by the source owner"]
fn strata_prefill_moe_program_runs_in_order_refuses_earliest_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(512 * 1024 * 1024).unwrap();
    let result = run_program_cases(&context);
    let leaked = context.allocated_bytes();
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(leaked, 0, "bytes still allocated after close");
}

#[path = "moe_prefill_batch_gpu/bytes_of_fn.rs"]
mod bytes_of_fn;
#[allow(unused_imports)]
use bytes_of_fn::bf_bits;
#[allow(unused_imports)]
use bytes_of_fn::bf_value;
#[allow(unused_imports)]
use bytes_of_fn::bytes_of;
#[allow(unused_imports)]
use bytes_of_fn::close;
#[allow(unused_imports)]
use bytes_of_fn::f16_bits;
#[allow(unused_imports)]
use bytes_of_fn::f16_value;
#[allow(unused_imports)]
use bytes_of_fn::halves_of;
#[allow(unused_imports)]
use bytes_of_fn::mismatch;
#[allow(unused_imports)]
use bytes_of_fn::pattern;
#[allow(unused_imports)]
use bytes_of_fn::q8_0;
#[allow(unused_imports)]
use bytes_of_fn::read;
#[allow(unused_imports)]
use bytes_of_fn::sigm;
#[allow(unused_imports)]
use bytes_of_fn::upload;
#[allow(unused_imports)]
use bytes_of_fn::words_of;
#[path = "moe_prefill_batch_gpu/impl_fixture.rs"]
mod impl_fixture;
#[allow(unused_imports)]
use impl_fixture::{Window, run_case};
#[path = "moe_prefill_batch_gpu/program_cases_fn.rs"]
mod program_cases_fn;
#[allow(unused_imports)]
use program_cases_fn::run_program_cases;
#[path = "moe_prefill_batch_gpu/clean_window_check.rs"]
mod clean_window_check;
#[allow(unused_imports)]
use clean_window_check::check_clean;
