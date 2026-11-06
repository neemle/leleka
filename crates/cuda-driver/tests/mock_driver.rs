#![cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]

use leleka_cuda_driver::Driver;
use std::{fs, path::PathBuf, process::Command};

#[derive(Debug)]
struct Row {
    stage: String,
    code: i32,
    current: usize,
    depth: usize,
    live: usize,
    charged: usize,
    bytes: usize,
}

const SCENARIOS: &[&str] = &[
    "success",
    "bounds",
    "missing",
    "missing_cuInit",
    "missing_cuDriverGetVersion",
    "missing_cuDeviceGet",
    "missing_cuCtxCreate_v2",
    "missing_cuCtxDestroy_v2",
    "missing_cuCtxPushCurrent_v2",
    "missing_cuCtxPopCurrent_v2",
    "missing_cuCtxSynchronize",
    "missing_cuMemAlloc_v2",
    "missing_cuMemFree_v2",
    "missing_cuMemcpyHtoD_v2",
    "init",
    "version",
    "device",
    "create",
    "create_pop",
    "push",
    "pop",
    "wrong_pop",
    "operation_wrong_pop",
    "context_sync",
    "alloc",
    "htod",
    "dtoh",
    "sync_htod",
    "sync_dtoh",
    "htod_sync",
    "dtoh_sync",
    "free",
    "destroy",
    "missing_cuModuleLoadData",
    "missing_cuModuleGetFunction",
    "missing_cuModuleUnload",
    "missing_cuLaunchKernel",
    "vector_1",
    "vector_127",
    "vector_128",
    "vector_129",
    "vector_1025",
    "vector_cache",
    "vector_contexts",
    "vector_bounds",
    "vector_same_input",
    "vector_load",
    "vector_lookup",
    "vector_null_load",
    "vector_null_function",
    "vector_launch",
    "vector_sync",
    "vector_launch_sync",
    "vector_launch_sync_pop",
    "vector_pop",
    "vector_wrong_pop",
    "vector_unload",
    "vector_lookup_unload",
    "vector_close_pop",
    "vector_close_destroy",
    "vector_push",
    "matvec_1",
    "matvec_127",
    "matvec_128",
    "matvec_129",
    "matvec_1025",
    "matvec_n1",
    "matvec_same_input",
    "matvec_arithmetic",
    "matvec_bounds",
    "matvec_cache",
    "matvec_contexts",
    "matvec_interleave",
    "matvec_interleave_reverse",
    "matvec_load",
    "matvec_lookup",
    "matvec_null_load",
    "matvec_null_function",
    "matvec_launch",
    "matvec_sync",
    "matvec_launch_sync",
    "matvec_launch_sync_pop",
    "matvec_pop",
    "matvec_wrong_pop",
    "matvec_lookup_unload",
    "matvec_push",
    "matvec_unload",
    "matvec_close_pop",
    "matvec_close_wrong_pop",
    "matvec_close_destroy",
    "matvec_close_push",
    "matvec_unload_destroy",
    "matvec_both_unload_add",
    "matvec_both_unload_matvec",
    "matvec_both_pop_add",
    "matvec_both_pop_matvec",
    "matvec_both_wrong_pop_add",
    "matvec_both_wrong_pop_matvec",
    "matvec_both_push_add",
    "matvec_both_push_matvec",
];

const SCENARIO_FAILURES: &[(&str, &str)] = &[
    ("matvec_load", "load"),
    ("matvec_lookup", "lookup"),
    ("matvec_launch", "launch"),
    ("matvec_sync", "sync:3"),
    ("matvec_launch_sync", "launch,sync:3"),
    ("matvec_launch_sync_pop", "launch,sync:3,pop:7"),
    ("matvec_pop", "pop:7"),
    ("matvec_lookup_unload", "lookup,unload"),
    ("matvec_push", "push:6"),
    ("matvec_unload", "unload"),
    ("matvec_close_pop", "pop:14"),
    ("matvec_close_push", "push:13"),
    ("matvec_close_destroy", "destroy"),
    ("matvec_unload_destroy", "unload,destroy"),
    ("matvec_both_unload_add", "unload"),
    ("matvec_both_unload_matvec", "unload:2"),
    ("matvec_both_pop_add", "pop:18"),
    ("matvec_both_pop_matvec", "pop:19"),
    ("matvec_both_push_add", "push:17"),
    ("matvec_both_push_matvec", "push:18"),
    ("vector_load", "load"),
    ("vector_lookup", "lookup"),
    ("vector_launch", "launch"),
    ("vector_sync", "sync:3"),
    ("vector_launch_sync", "launch,sync:3"),
    ("vector_launch_sync_pop", "launch,sync:3,pop:7"),
    ("vector_pop", "pop:7"),
    ("vector_unload", "unload"),
    ("vector_lookup_unload", "lookup,unload"),
    ("vector_close_pop", "pop:14"),
    ("vector_close_destroy", "destroy"),
    ("vector_push", "push:6"),
    ("create_pop", "pop"),
    ("pop", "pop:2"),
    ("sync_htod", "sync"),
    ("sync_dtoh", "sync:2"),
    ("htod_sync", "htod,sync"),
    ("dtoh_sync", "dtoh,sync:2"),
    ("context_sync", "sync"),
];
const WRONG_POP: &[(&str, &str)] = &[
    ("wrong_pop", "1"),
    ("operation_wrong_pop", "2"),
    ("vector_wrong_pop", "7"),
    ("matvec_wrong_pop", "7"),
    ("matvec_close_wrong_pop", "14"),
    ("matvec_both_wrong_pop_add", "18"),
    ("matvec_both_wrong_pop_matvec", "19"),
];
const COPY_POISON: &[&str] = &["sync_htod", "sync_dtoh", "htod_sync", "dtoh_sync"];

// Expected values and geometry are derived from FR-VADD-1..5 and the NVIDIA
// launch ABI, independent of the wrapper/PTX implementation. CPU mock results
// are host dataflow/ownership evidence only.
const VECTOR_EXECUTION_FAILURES: &[&str] = &[
    "vector_load",
    "vector_lookup",
    "vector_null_load",
    "vector_null_function",
    "vector_launch",
    "vector_sync",
    "vector_launch_sync",
    "vector_launch_sync_pop",
    "vector_pop",
    "vector_wrong_pop",
    "vector_lookup_unload",
    "vector_push",
];
const VECTOR_POISON: &[&str] = &[
    "vector_sync",
    "vector_launch_sync",
    "vector_launch_sync_pop",
    "vector_pop",
    "vector_wrong_pop",
    "vector_lookup_unload",
];
const VECTOR_ERRORS: &[(&str, &[&str])] = &[
    ("vector_load", &["cuModuleLoadData"]),
    ("vector_lookup", &["cuModuleGetFunction"]),
    (
        "vector_lookup_unload",
        &["cuModuleGetFunction", "cuModuleUnload"],
    ),
    ("vector_launch", &["cuLaunchKernel"]),
    ("vector_sync", &["cuCtxSynchronize"]),
    (
        "vector_launch_sync",
        &["cuLaunchKernel", "cuCtxSynchronize"],
    ),
    (
        "vector_launch_sync_pop",
        &["cuLaunchKernel", "cuCtxSynchronize", "cuCtxPopCurrent_v2"],
    ),
    ("vector_pop", &["cuCtxPopCurrent_v2"]),
    ("vector_push", &["cuCtxPushCurrent_v2"]),
];
struct VectorFixture<'a> {
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
    a: leleka_cuda_driver::DeviceBuffer<'a>,
    b: leleka_cuda_driver::DeviceBuffer<'a>,
    out: leleka_cuda_driver::DeviceBuffer<'a>,
    av: Vec<f32>,
    bv: Vec<f32>,
    count: usize,
    bytes: usize,
}
const ARITHMETIC_FIXTURES: &[(&[u32], &[u32], u32)] = &[
    (&[0x4b800000, 0x3f800000, 0xcb800000], &[0x3f800000; 3], 0),
    (&[0xbf800000, 0x3f800001], &[0x3f800000, 0x3f7ffffe], 0),
    (&[0x80000000], &[0x3f800000], 0),
    (&[0], &[0xbf800000], 0),
    (&[1], &[0x3f800000], 1),
    (&[0x00800000], &[0x3f000000], 0x00400000),
    (&[1], &[0x3f000000], 0),
    (&[3], &[0x3f000000], 2),
    (&[0x7f7fffff], &[0x40000000], 0x7f800000),
    (&[0xff800000], &[0x3f800000], 0xff800000),
    (&[0x7f800000, 0xff800000], &[0x3f800000; 2], 0x7fc00000),
    (&[0x7fc00000], &[0x3f800000], 0x7fc00000),
    (&[0x7f800000], &[0], 0x7fc00000),
];
const MATVEC_EXECUTION_FAILURES: &[&str] = &[
    "matvec_load",
    "matvec_lookup",
    "matvec_null_load",
    "matvec_null_function",
    "matvec_launch",
    "matvec_sync",
    "matvec_launch_sync",
    "matvec_launch_sync_pop",
    "matvec_pop",
    "matvec_wrong_pop",
    "matvec_lookup_unload",
    "matvec_push",
];
const MATVEC_POISON: &[&str] = &[
    "matvec_sync",
    "matvec_launch_sync",
    "matvec_launch_sync_pop",
    "matvec_pop",
    "matvec_wrong_pop",
    "matvec_lookup_unload",
];
const MATVEC_ERRORS: &[(&str, &[&str])] = &[
    ("matvec_load", &["cuModuleLoadData"]),
    ("matvec_lookup", &["cuModuleGetFunction"]),
    (
        "matvec_lookup_unload",
        &["cuModuleGetFunction", "cuModuleUnload"],
    ),
    ("matvec_launch", &["cuLaunchKernel"]),
    ("matvec_sync", &["cuCtxSynchronize"]),
    (
        "matvec_launch_sync",
        &["cuLaunchKernel", "cuCtxSynchronize"],
    ),
    (
        "matvec_launch_sync_pop",
        &["cuLaunchKernel", "cuCtxSynchronize", "cuCtxPopCurrent_v2"],
    ),
    ("matvec_pop", &["cuCtxPopCurrent_v2"]),
    ("matvec_push", &["cuCtxPushCurrent_v2"]),
];
struct MatvecFixture<'a> {
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
    a: leleka_cuda_driver::DeviceBuffer<'a>,
    b: leleka_cuda_driver::DeviceBuffer<'a>,
    out: leleka_cuda_driver::DeviceBuffer<'a>,
    matrix: Vec<f32>,
    vector: Vec<f32>,
    rows: usize,
    columns: usize,
}

#[path = "mock_driver/isolated_cpu_elf_matrix.rs"]
mod isolated_cpu_elf_matrix;

#[path = "mock_driver/trace_fn.rs"]
mod trace_fn;
#[allow(unused_imports)]
use trace_fn::trace;
#[allow(unused_imports)]
use trace_fn::valid_context_trace;
#[allow(unused_imports)]
use trace_fn::cuda_errors;
#[allow(unused_imports)]
use trace_fn::run_fixture_case;
#[allow(unused_imports)]
use trace_fn::scenario_command;
#[allow(unused_imports)]
use trace_fn::scenario_failure;
#[allow(unused_imports)]
use trace_fn::configure_faults;
#[allow(unused_imports)]
use trace_fn::bootstrap_load_failure;
#[allow(unused_imports)]
use trace_fn::bootstrap_child;
#[allow(unused_imports)]
use trace_fn::bootstrap_create;
#[allow(unused_imports)]
use trace_fn::bootstrap_early_fault;
#[allow(unused_imports)]
use trace_fn::bootstrap_allocation_bounds;
#[allow(unused_imports)]
use trace_fn::bootstrap_buffer_path;
#[allow(unused_imports)]
use trace_fn::bootstrap_buffer_bounds;
#[path = "mock_driver/bootstrap_copies_fn.rs"]
mod bootstrap_copies_fn;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copies;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copy_errors;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_htod_fault;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_dtoh_fault;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_release;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_close;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copy_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_pending_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_failed_copy_sync;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_final_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_count;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_fixture;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_call;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_child;
#[path = "mock_driver/vector_bounds_fn.rs"]
mod vector_bounds_fn;
#[allow(unused_imports)]
use vector_bounds_fn::vector_bounds;
#[allow(unused_imports)]
use vector_bounds_fn::vector_error;
#[allow(unused_imports)]
use vector_bounds_fn::vector_poison_refusals;
#[allow(unused_imports)]
use vector_bounds_fn::vector_expected;
#[allow(unused_imports)]
use vector_bounds_fn::vector_success;
#[allow(unused_imports)]
use vector_bounds_fn::vector_second_context;
#[allow(unused_imports)]
use vector_bounds_fn::vector_close;
#[allow(unused_imports)]
use vector_bounds_fn::vector_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_cache_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_successful_cache_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_launch_sync;
#[allow(unused_imports)]
use vector_bounds_fn::vector_fault_trace;
#[path = "mock_driver/vector_module_context_trace_fn.rs"]
mod vector_module_context_trace_fn;
#[allow(unused_imports)]
use vector_module_context_trace_fn::vector_module_context_trace;
#[allow(unused_imports)]
use vector_module_context_trace_fn::f32_bytes;
#[allow(unused_imports)]
use vector_module_context_trace_fn::rounded_product;
#[allow(unused_imports)]
use vector_module_context_trace_fn::rounded_add;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_oracle;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_f32_output;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_arithmetic;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_arithmetic_fixture;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_rows;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_fixture;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_call;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_child;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_bounds;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_matvec_dimensions;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_matvec_foreign;
#[path = "mock_driver/check_matvec_lengths_fn.rs"]
mod check_matvec_lengths_fn;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_lengths;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_bad_length;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_error;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_poison_refusals;
#[allow(unused_imports)]
use check_matvec_lengths_fn::release_poisoned_fixture;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_poison_trace;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_success;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_interleave;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_second_context;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_close;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_trace;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_cache_trace;
#[path = "mock_driver/matvec_launch_count_fn.rs"]
mod matvec_launch_count_fn;
#[allow(unused_imports)]
use matvec_launch_count_fn::matvec_launch_count;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_matvec_geometry;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_matvec_both_cleanup;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_launch_sync;
