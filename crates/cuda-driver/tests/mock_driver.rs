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
fn trace() -> Vec<Row> {
    let path = std::env::var("MOCK_CUDA_TRACE").unwrap();
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|line| {
            let v: Vec<_> = line.split_whitespace().collect();
            assert_eq!(v.len(), 7);
            Row {
                stage: v[0].into(),
                code: v[1].parse().unwrap(),
                current: v[2].parse().unwrap(),
                depth: v[3].parse().unwrap(),
                live: v[4].parse().unwrap(),
                charged: v[5].parse().unwrap(),
                bytes: v[6].parse().unwrap(),
            }
        })
        .collect()
}
fn valid_context_trace(rows: &[Row]) {
    for row in rows.iter().filter(|row| row.code == 0) {
        if ["alloc", "htod", "dtoh", "sync", "free"].contains(&row.stage.as_str()) {
            assert_eq!(row.current, 0x22, "{row:?}");
            assert_eq!(row.depth, 1, "{row:?}");
            assert_eq!(row.live, 1);
        }
        if row.stage == "pop" {
            assert_eq!(row.current, 0x11, "{row:?}");
            assert_eq!(row.depth, 0);
        }
    }
}

fn cuda_errors(error: &leleka_cuda_driver::Error) -> Vec<(&'static str, i32)> {
    match error {
        leleka_cuda_driver::Error::Driver { operation, code } => vec![(*operation, *code)],
        leleka_cuda_driver::Error::Multiple { primary, secondary } => {
            let mut errors = cuda_errors(primary);
            errors.extend(cuda_errors(secondary));
            errors
        }
        _ => Vec::new(),
    }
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

#[test]
#[ignore = "requires isolated CPU-only fake libcuda harness"]
fn isolated_cpu_elf_matrix() {
    assert_eq!(
        std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(),
        Ok("1"),
        "run only the isolated synthetic ELF harness"
    );
    let root = PathBuf::from(std::env::var("LELEKA_CUDA_MOCK_ROOT").unwrap());
    assert!(root.is_absolute());
    for scenario in SCENARIOS {
        run_fixture_case(&root, scenario);
    }
}
fn run_fixture_case(root: &std::path::Path, scenario: &str) {
    let mut command = scenario_command(root, scenario);
    configure_faults(&mut command, scenario);
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "scenario {scenario}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    println!("synthetic CPU ELF scenario {scenario}: PASS");
}
fn scenario_command(root: &std::path::Path, scenario: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "fixture_child", "--ignored", "--nocapture"])
        .env("LELEKA_CUDA_CASE", scenario)
        .env("MOCK_CUDA_TRACE", root.join(format!("trace-{scenario}")))
        .env_remove("MOCK_CUDA_FAIL")
        .env_remove("MOCK_CUDA_WRONG_POP")
        .env_remove("MOCK_CUDA_NULL_LOAD")
        .env_remove("MOCK_CUDA_NULL_FUNCTION")
        .env_remove("MOCK_CUDA_VECTOR");
    if scenario.starts_with("vector_") || scenario.starts_with("matvec_") {
        command.env("MOCK_CUDA_VECTOR", "1");
    }
    let library = if scenario.starts_with("missing") {
        scenario
    } else {
        "complete"
    };
    command.env("LD_LIBRARY_PATH", root.join(library));
    command
}
fn scenario_failure(scenario: &str) -> Option<&str> {
    if let Some(row) = SCENARIO_FAILURES.iter().find(|row| row.0 == scenario) {
        return Some(row.1);
    }
    if scenario.starts_with("matvec_") || scenario.starts_with("vector_") {
        return None;
    }
    if [
        "success",
        "bounds",
        "missing",
        "wrong_pop",
        "operation_wrong_pop",
    ]
    .contains(&scenario)
    {
        return None;
    }
    Some(scenario)
}
fn configure_faults(command: &mut Command, scenario: &str) {
    if let Some(failure) = scenario_failure(scenario) {
        command.env("MOCK_CUDA_FAIL", failure);
    }
    if let Some(row) = WRONG_POP.iter().find(|row| row.0 == scenario) {
        command.env("MOCK_CUDA_WRONG_POP", row.1);
    }
    if ["vector_null_load", "matvec_null_load"].contains(&scenario) {
        command.env("MOCK_CUDA_NULL_LOAD", "1");
    }
    if ["vector_null_function", "matvec_null_function"].contains(&scenario) {
        command.env("MOCK_CUDA_NULL_FUNCTION", "1");
    }
}

#[test]
#[ignore = "invoked only by isolated_cpu_elf_matrix with synthetic library"]
fn fixture_child() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").unwrap(), "1");
    let case = std::env::var("LELEKA_CUDA_CASE").unwrap();
    if case == "matvec_arithmetic" {
        matvec_arithmetic();
    } else if case.starts_with("matvec_") {
        matvec_child(&case);
    } else if case.starts_with("vector_") {
        vector_child(&case);
    } else if case.starts_with("missing") || ["init", "version"].contains(&case.as_str()) {
        bootstrap_load_failure(&case);
    } else {
        bootstrap_child(&case);
    }
}
fn bootstrap_load_failure(case: &str) {
    let error = Driver::load()
        .err()
        .expect("missing ABI/init/version must fail");
    if case.starts_with("missing") {
        let symbol = case.strip_prefix("missing_").unwrap_or("cuMemcpyDtoH_v2");
        assert!(matches!(error,leleka_cuda_driver::Error::MissingSymbol(actual) if actual==symbol));
    }
    let rows = trace();
    if case.starts_with("missing") {
        assert!(rows.is_empty(), "symbol resolution must precede init");
    } else {
        assert!(rows.iter().any(|row| row.stage == case && row.code == 700));
    }
}
fn bootstrap_child(case: &str) {
    let driver = Driver::load().unwrap();
    assert_eq!(driver.version(), 13000);
    if case == "device" {
        assert!(driver.device(0).is_err());
        return;
    }
    assert!(driver.device(-1).is_err());
    let device = driver.device(0).unwrap();
    if bootstrap_create(&device, case) {
        return;
    }
    let context = device.create_context(16).unwrap();
    assert_eq!(context.budget_bytes(), 16);
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(trace().last().unwrap().current, 0x11);
    if bootstrap_early_fault(&context, case) {
        drop(context);
        valid_context_trace(&trace());
        return;
    }
    if case == "bounds" {
        bootstrap_allocation_bounds(&context);
    }
    let output = bootstrap_buffer_path(&context, case);
    bootstrap_close(context, case);
    let rows = trace();
    bootstrap_copy_trace(case, &rows, output);
    bootstrap_final_trace(case, &rows);
}
fn bootstrap_create(device: &leleka_cuda_driver::Device<'_>, case: &str) -> bool {
    if case == "bounds" {
        let before = trace().len();
        assert!(device.create_context(0).is_err());
        assert!(device.create_context(usize::MAX).is_err());
        assert_eq!(trace().len(), before);
    }
    if !["create", "create_pop", "wrong_pop"].contains(&case) {
        return false;
    }
    assert!(device.create_context(16).is_err());
    let rows = trace();
    if case == "create" {
        assert!(!rows.iter().any(|row| row.stage == "destroy"));
    } else {
        assert!(
            rows.iter()
                .any(|row| row.stage == "destroy" && row.code == 0)
        );
    }
    true
}
fn bootstrap_early_fault(context: &leleka_cuda_driver::Context<'_>, case: &str) -> bool {
    if case == "context_sync" {
        assert!(context.synchronize().is_err());
        return true;
    }
    if !["alloc", "push", "pop", "operation_wrong_pop"].contains(&case) {
        return false;
    }
    assert!(context.allocate(8).is_err());
    if ["pop", "operation_wrong_pop"].contains(&case) {
        let before = trace().len();
        assert!(context.allocate(8).is_err());
        assert!(context.synchronize().is_err());
        assert_eq!(trace().len(), before, "poison must reject native work");
    } else {
        assert_eq!(context.allocated_bytes(), 0);
    }
    true
}
fn bootstrap_allocation_bounds(context: &leleka_cuda_driver::Context<'_>) {
    let before = trace().len();
    assert!(context.allocate(0).is_err());
    assert!(context.allocate(17).is_err());
    assert!(context.allocate(usize::MAX).is_err());
    assert_eq!(trace().len(), before);
}
fn bootstrap_buffer_path(context: &leleka_cuda_driver::Context<'_>, case: &str) -> [u8; 8] {
    let mut buffer = context.allocate(8).unwrap();
    assert_eq!(buffer.len(), 8);
    assert_eq!(context.allocated_bytes(), 8);
    if case == "bounds" {
        bootstrap_buffer_bounds(context, &mut buffer);
    }
    let output = bootstrap_copies(context, &mut buffer, case);
    bootstrap_release(context, buffer, case);
    output
}
fn bootstrap_buffer_bounds(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &mut leleka_cuda_driver::DeviceBuffer<'_>,
) {
    let before = trace().len();
    assert!(context.allocate(9).is_err());
    assert!(buffer.copy_from(&[1; 7]).is_err());
    assert!(buffer.copy_from(&[1; 9]).is_err());
    let mut short = [0x99; 7];
    assert!(buffer.copy_to(&mut short).is_err());
    assert_eq!(short, [0x99; 7]);
    assert_eq!(
        trace().len(),
        before,
        "bounds reject before driver mutation"
    );
}
fn bootstrap_copies(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &mut leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
) -> [u8; 8] {
    let mut input = [0, 1, 2, 3, 0xff, 0x80, 0x55, 0xaa];
    let mut output = [0x99; 8];
    if ["htod", "sync_htod", "htod_sync"].contains(&case) {
        bootstrap_htod_fault(context, buffer, case, &mut input);
    } else {
        buffer.copy_from(&input).unwrap();
        if ["dtoh", "sync_dtoh", "dtoh_sync"].contains(&case) {
            bootstrap_dtoh_fault(context, buffer, case, &mut output);
        } else {
            buffer.copy_to(&mut output).unwrap();
            assert_eq!(output, input);
        }
    }
    output
}
fn bootstrap_copy_errors(case: &str, copy: &'static str) -> Vec<(&'static str, i32)> {
    if case.starts_with("sync_") {
        vec![("cuCtxSynchronize", 700)]
    } else if case.ends_with("_sync") {
        vec![(copy, 700), ("cuCtxSynchronize", 700)]
    } else {
        vec![(copy, 700)]
    }
}
fn bootstrap_htod_fault(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &mut leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
    input: &mut [u8; 8],
) {
    let error = buffer.copy_from(input).unwrap_err();
    assert_eq!(
        cuda_errors(&error),
        bootstrap_copy_errors(case, "cuMemcpyHtoD_v2"),
        "copy/completion errors retained in order"
    );
    input.fill(0);
    std::hint::black_box(*input);
    if ["sync_htod", "htod_sync"].contains(&case) {
        let before = trace().len();
        assert!(context.allocate(1).is_err());
        assert_eq!(trace().len(), before);
    }
}
fn bootstrap_dtoh_fault(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: &leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
    output: &mut [u8; 8],
) {
    let error = buffer.copy_to(output).unwrap_err();
    assert_eq!(
        cuda_errors(&error),
        bootstrap_copy_errors(case, "cuMemcpyDtoH_v2"),
        "copy/completion errors retained in order"
    );
    assert_eq!(*output, [0x99; 8], "failed copy must not publish staging");
    if ["sync_dtoh", "dtoh_sync"].contains(&case) {
        let before = trace().len();
        assert!(context.synchronize().is_err());
        assert_eq!(trace().len(), before);
    }
}
const COPY_POISON: &[&str] = &["sync_htod", "sync_dtoh", "htod_sync", "dtoh_sync"];
fn bootstrap_release(
    context: &leleka_cuda_driver::Context<'_>,
    buffer: leleka_cuda_driver::DeviceBuffer<'_>,
    case: &str,
) {
    if case == "free" {
        let error = buffer.release().unwrap_err();
        assert_eq!(cuda_errors(&error), vec![("cuMemFree_v2", 700)]);
        assert_eq!(context.allocated_bytes(), 8);
    } else if COPY_POISON.contains(&case) {
        drop(buffer);
    } else {
        buffer.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
}
fn bootstrap_close(context: leleka_cuda_driver::Context<'_>, case: &str) {
    if case == "destroy" {
        assert_eq!(
            cuda_errors(&context.close().unwrap_err()),
            vec![("cuCtxDestroy_v2", 700)]
        );
    } else if COPY_POISON.contains(&case) {
        drop(context);
    } else {
        context.close().unwrap();
    }
}
fn bootstrap_copy_trace(case: &str, rows: &[Row], output: [u8; 8]) {
    bootstrap_pending_trace(case, rows, output);
    bootstrap_failed_copy_sync(case, rows);
}
fn bootstrap_pending_trace(case: &str, rows: &[Row], output: [u8; 8]) {
    if case == "sync_htod" {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_htod" && r.code == 0 && r.bytes == 644),
            "delayed source retained original owned bytes after caller input changed"
        );
    }
    if case == "sync_dtoh" {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_dtoh" && r.bytes == 8)
        );
        assert_eq!(
            output, [0x99; 8],
            "completion after failed sync targets retained staging, never caller output"
        );
    }
}
fn bootstrap_failed_copy_sync(case: &str, rows: &[Row]) {
    if ["htod", "dtoh", "htod_sync", "dtoh_sync"].contains(&case) {
        let copy = if case.starts_with("htod") {
            "htod"
        } else {
            "dtoh"
        };
        let index = rows
            .iter()
            .position(|r| r.stage == copy && r.code == 700)
            .unwrap();
        assert_eq!(
            rows[index + 1].stage,
            "sync",
            "sync must be attempted after copy failure"
        );
        assert_eq!(
            rows[index + 1].code,
            if case.ends_with("_sync") { 700 } else { 0 }
        );
    }
}
fn bootstrap_final_trace(case: &str, rows: &[Row]) {
    valid_context_trace(rows);
    assert!(
        rows.iter().any(|r| r.stage == "destroy"),
        "owned context cleanup attempted"
    );
    assert!(
        !rows.iter().any(|r| r.stage == "unsafe_pending_free"),
        "pending copy device freed early"
    );
    for r in rows.iter().filter(|r| r.stage == "alloc" && r.code == 0) {
        assert_eq!(r.bytes, 8);
        assert_eq!(r.charged, 8);
    }
    if case != "destroy" {
        let r = rows
            .iter()
            .rev()
            .find(|r| r.stage == "destroy" && r.code == 0)
            .unwrap();
        assert_eq!(r.live, 0);
        assert_eq!(r.charged, 0);
        assert_eq!(r.current, 0x11);
    }
}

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
fn vector_count(case: &str) -> usize {
    case.strip_prefix("vector_").unwrap().parse().unwrap_or(129)
}
fn vector_fixture<'a>(
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
) -> VectorFixture<'a> {
    let count = vector_count(case);
    let bytes = count * 4;
    let mut a = context.allocate(bytes).unwrap();
    let mut b = context.allocate(bytes).unwrap();
    let out = context.allocate(bytes).unwrap();
    let av: Vec<_> = (0..count)
        .map(|i| (i as i32 % 31 - 15) as f32 * 0.5)
        .collect();
    let bv: Vec<_> = (0..count)
        .map(|i| (i as i32 % 23 - 11) as f32 * 0.25)
        .collect();
    a.copy_from(&f32_bytes(&av)).unwrap();
    b.copy_from(&f32_bytes(&bv)).unwrap();
    VectorFixture {
        context,
        case,
        a,
        b,
        out,
        av,
        bv,
        count,
        bytes,
    }
}
fn vector_call(f: &mut VectorFixture<'_>) -> leleka_cuda_driver::Result<()> {
    f.context.vector_add_f32(
        &f.a,
        if f.case == "vector_same_input" {
            &f.a
        } else {
            &f.b
        },
        &mut f.out,
    )
}
fn vector_child(case: &str) {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let bytes = vector_count(case) * 4;
    let context = device.create_context(bytes * 4 + 16).unwrap();
    let mut f = vector_fixture(&context, case);
    if case == "vector_bounds" {
        vector_bounds(&device, &mut f);
    }
    let result = vector_call(&mut f);
    if VECTOR_EXECUTION_FAILURES.contains(&case) {
        vector_error(case, result.unwrap_err());
        if VECTOR_POISON.contains(&case) {
            vector_poison_refusals(&mut f);
        }
    } else {
        result.unwrap();
        vector_success(&device, &mut f);
    }
    let count = f.count;
    drop(f);
    vector_close(case, context.close());
    let rows = trace();
    vector_trace(case, count, &rows);
}
fn vector_bounds(device: &leleka_cuda_driver::Device<'_>, f: &mut VectorFixture<'_>) {
    use leleka_cuda_driver::Error;
    let foreign = device.create_context(f.bytes * 3).unwrap();
    let foreign_input = foreign.allocate(f.bytes).unwrap();
    let short = f.context.allocate(4).unwrap();
    let odd = f.context.allocate(3).unwrap();
    let mut odd_out = f.context.allocate(3).unwrap();
    let before = trace().len();
    assert!(matches!(
        f.context.vector_add_f32(&foreign_input, &f.b, &mut f.out),
        Err(Error::ContextMismatch)
    ));
    assert!(f.context.vector_add_f32(&f.a, &short, &mut f.out).is_err());
    assert!(f.context.vector_add_f32(&odd, &odd, &mut odd_out).is_err());
    assert_eq!(trace().len(), before, "validation before ABI mutation");
    drop((foreign_input, short, odd, odd_out));
    foreign.close().unwrap();
}
fn vector_error(case: &str, error: leleka_cuda_driver::Error) {
    use leleka_cuda_driver::Error;
    let expected = VECTOR_ERRORS
        .iter()
        .find(|r| r.0 == case)
        .map(|r| r.1)
        .unwrap_or(&[]);
    assert_eq!(
        cuda_errors(&error),
        expected.iter().map(|&s| (s, 700)).collect::<Vec<_>>()
    );
    if case == "vector_null_load" {
        assert!(matches!(
            error,
            Error::InvalidDriverValue("cuModuleLoadData")
        ));
    }
    if case == "vector_null_function" {
        assert!(matches!(
            error,
            Error::InvalidDriverValue("cuModuleGetFunction")
        ));
    }
    if case == "vector_wrong_pop" {
        assert_eq!(error, Error::UnexpectedContext);
    }
}
fn vector_poison_refusals(f: &mut VectorFixture<'_>) {
    use leleka_cuda_driver::Error;
    let before = trace().len();
    assert!(vector_call(f).is_err());
    assert_eq!(
        f.context.matvec_f32(&f.a, &f.b, &mut f.out, 1, f.count),
        Err(Error::ContextPoisoned)
    );
    assert!(f.context.allocate(4).is_err());
    assert!(f.a.copy_from(&f32_bytes(&f.av)).is_err());
    assert!(f.context.synchronize().is_err());
    assert_eq!(trace().len(), before, "poison admits zero native work");
    let churn: Vec<_> = (0..1024).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
    std::hint::black_box(churn);
}
fn vector_expected(f: &VectorFixture<'_>) -> Vec<u32> {
    f.av.iter()
        .zip(if f.case == "vector_same_input" {
            &f.av
        } else {
            &f.bv
        })
        .map(|(a, b)| (a + b).to_bits())
        .collect()
}
fn vector_success(device: &leleka_cuda_driver::Device<'_>, f: &mut VectorFixture<'_>) {
    if f.case == "vector_cache" {
        vector_call(f).unwrap();
    }
    let mut output = vec![0; f.bytes];
    f.out.copy_to(&mut output).unwrap();
    let actual: Vec<_> = output
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_ne_bytes(*v))
        .collect();
    assert_eq!(
        actual,
        vector_expected(f),
        "independent exact finite f32 reference"
    );
    let mut unchanged = vec![0; f.bytes];
    f.a.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.av));
    f.b.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.bv));
    if f.case == "vector_contexts" {
        vector_second_context(device, f, &mut output);
    }
}
fn vector_second_context(
    device: &leleka_cuda_driver::Device<'_>,
    f: &VectorFixture<'_>,
    output: &mut [u8],
) {
    let second = device.create_context(f.bytes * 3).unwrap();
    let mut x = second.allocate(f.bytes).unwrap();
    let mut y = second.allocate(f.bytes).unwrap();
    let mut z = second.allocate(f.bytes).unwrap();
    x.copy_from(&f32_bytes(&f.av)).unwrap();
    y.copy_from(&f32_bytes(&f.bv)).unwrap();
    second.vector_add_f32(&x, &y, &mut z).unwrap();
    z.copy_to(output).unwrap();
    assert_eq!(
        output,
        f32_bytes(
            &f.av
                .iter()
                .zip(&f.bv)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        )
    );
    drop((x, y, z));
    second.close().unwrap();
}
fn vector_close(case: &str, closed: leleka_cuda_driver::Result<()>) {
    let operation = match case {
        "vector_unload" => Some("cuModuleUnload"),
        "vector_close_pop" => Some("cuCtxPopCurrent_v2"),
        "vector_close_destroy" => Some("cuCtxDestroy_v2"),
        _ => None,
    };
    if let Some(operation) = operation {
        assert_eq!(cuda_errors(&closed.unwrap_err()), vec![(operation, 700)]);
    } else {
        closed.unwrap();
    }
}
fn vector_trace(case: &str, count: usize, rows: &[Row]) {
    assert!(!rows.iter().any(|r| {
        [
            "unsafe_pending_free",
            "unsafe_pending_unload",
            "stack_arguments",
        ]
        .contains(&r.stage.as_str())
    }));
    vector_cache_trace(case, count, rows);
    vector_launch_sync(rows);
    vector_fault_trace(case, count, rows);
    vector_module_context_trace(rows);
    if case != "vector_close_destroy" {
        let last = rows
            .iter()
            .rev()
            .find(|r| r.stage == "destroy" && r.code == 0)
            .unwrap();
        assert_eq!(last.current, 0x11);
        assert_eq!(last.live, 0);
        assert_eq!(last.charged, 0);
    }
}
fn vector_cache_trace(case: &str, count: usize, rows: &[Row]) {
    let modules = if case == "vector_contexts" { 2 } else { 1 };
    if !["vector_load", "vector_null_load", "vector_push"].contains(&case) {
        assert_eq!(
            rows.iter()
                .filter(|r| r.stage == "load" && r.code == 0)
                .count(),
            modules
        );
    }
    if !VECTOR_EXECUTION_FAILURES.contains(&case) {
        vector_successful_cache_trace(case, count, rows, modules);
    }
}
fn vector_successful_cache_trace(case: &str, count: usize, rows: &[Row], modules: usize) {
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "lookup" && r.code == 0)
            .count(),
        modules
    );
    let launches = if ["vector_cache", "vector_contexts"].contains(&case) {
        2
    } else {
        1
    };
    assert_eq!(
        rows.iter().filter(|r| r.stage == "launch").count(),
        launches
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "geometry")
            .all(|r| r.bytes == count.div_ceil(128))
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "arguments")
            .all(|r| r.bytes == count)
    );
}
fn vector_launch_sync(rows: &[Row]) {
    for (i, row) in rows.iter().enumerate().filter(|(_, r)| r.stage == "launch") {
        assert!(
            rows[i + 1..]
                .iter()
                .take_while(|r| r.stage != "pop")
                .any(|r| r.stage == "sync"),
            "mandatory sync after any launch attempt"
        );
        assert!([0, 700].contains(&row.code));
    }
}
fn vector_fault_trace(case: &str, count: usize, rows: &[Row]) {
    if [
        "vector_sync",
        "vector_launch_sync",
        "vector_launch_sync_pop",
    ]
    .contains(&case)
    {
        assert_eq!(rows.iter().filter(|r| r.stage == "unload").count(), 0);
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_launch" && r.bytes == count)
        );
    }
    if ["vector_unload", "vector_lookup_unload"].contains(&case) {
        assert_eq!(
            rows.iter().filter(|r| r.stage == "unload").count(),
            1,
            "failed handle consumed once"
        );
    }
}
fn vector_module_context_trace(rows: &[Row]) {
    for stage in ["load", "lookup", "unload", "launch"] {
        for row in rows.iter().filter(|r| r.stage == stage && r.code == 0) {
            assert!([0x22, 0x23].contains(&row.current));
            assert_eq!(row.depth, 1);
        }
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
#[inline(never)]
fn rounded_product(a: f32, b: f32) -> f32 {
    std::hint::black_box(a * b)
}
#[inline(never)]
fn rounded_add(a: f32, b: f32) -> f32 {
    std::hint::black_box(a + b)
}
// Independent ascending binary32 oracle. Separate non-inlined operations
// publish f32 results, preventing multiplication from contracting into addition.
// Zero finite-bit tolerance; NaN payload/sign are intentionally unspecified.
fn matvec_oracle(matrix: &[f32], vector: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(vector.len())
        .map(|row| {
            row.iter()
                .zip(vector)
                .fold(0.0f32, |s, (&a, &b)| rounded_add(s, rounded_product(a, b)))
        })
        .collect()
}
fn check_f32_output(bytes: &[u8], expected: &[f32]) {
    assert_eq!(bytes.len(), expected.len() * 4);
    for (actual, expected) in bytes.as_chunks::<4>().0.iter().zip(expected) {
        let actual = f32::from_ne_bytes(*actual);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "zero finite-bit tolerance, including signed zero/infinity"
            );
        }
    }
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
fn matvec_arithmetic() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    // These expected bits are recorded independently of mock/wrapper/PTX.
    assert_eq!(rounded_add(rounded_add(16777216.0, -16777216.0), 1.0), 1.0);
    assert_ne!(
        f32::from_bits(0x3f800001)
            .mul_add(f32::from_bits(0x3f7ffffe), -1.0)
            .to_bits(),
        0
    );
    for &(a, b, bits) in ARITHMETIC_FIXTURES {
        check_arithmetic_fixture(&device, a, b, bits);
    }
    assert_eq!(
        trace()
            .iter()
            .filter(|r| r.stage == "pending_matvec")
            .count(),
        13
    );
}
fn check_arithmetic_fixture(
    device: &leleka_cuda_driver::Device<'_>,
    a: &[u32],
    b: &[u32],
    bits: u32,
) {
    let matrix: Vec<_> = a.iter().map(|&v| f32::from_bits(v)).collect();
    let vector: Vec<_> = b.iter().map(|&v| f32::from_bits(v)).collect();
    let expected = matvec_oracle(&matrix, &vector);
    if f32::from_bits(bits).is_nan() {
        assert!(expected[0].is_nan());
    } else {
        assert_eq!(expected[0].to_bits(), bits, "recorded recurrence fixture");
    }
    let budget = (matrix.len() + vector.len() + 1) * 4;
    let context = device.create_context(budget).unwrap();
    let mut a = context.allocate(matrix.len() * 4).unwrap();
    let mut b = context.allocate(vector.len() * 4).unwrap();
    let mut out = context.allocate(4).unwrap();
    a.copy_from(&f32_bytes(&matrix)).unwrap();
    b.copy_from(&f32_bytes(&vector)).unwrap();
    context
        .matvec_f32(&a, &b, &mut out, 1, vector.len())
        .unwrap();
    let mut bytes = [0u8; 4];
    out.copy_to(&mut bytes).unwrap();
    check_f32_output(&bytes, &expected);
    drop((a, b, out));
    context.close().unwrap();
}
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
fn matvec_rows(case: &str) -> usize {
    if case == "matvec_same_input" {
        1
    } else {
        case.strip_prefix("matvec_").unwrap().parse().unwrap_or(129)
    }
}
fn matvec_fixture<'a>(
    context: &'a leleka_cuda_driver::Context<'a>,
    case: &'a str,
) -> MatvecFixture<'a> {
    let rows = matvec_rows(case);
    let columns = if case == "matvec_n1" { 1 } else { 3 };
    let matrix: Vec<_> = (0..rows * columns)
        .map(|i| (i as i32 % 37 - 18) as f32 * 0.25)
        .collect();
    let vector: Vec<_> = (0..columns).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let mut a = context.allocate(rows * columns * 4).unwrap();
    let mut b = context.allocate(columns * 4).unwrap();
    let out = context.allocate(rows * 4).unwrap();
    a.copy_from(&f32_bytes(&matrix)).unwrap();
    b.copy_from(&f32_bytes(&vector)).unwrap();
    MatvecFixture {
        context,
        case,
        a,
        b,
        out,
        matrix,
        vector,
        rows,
        columns,
    }
}
fn matvec_call(f: &mut MatvecFixture<'_>) -> leleka_cuda_driver::Result<()> {
    f.context.matvec_f32(
        &f.a,
        if f.case == "matvec_same_input" {
            &f.a
        } else {
            &f.b
        },
        &mut f.out,
        f.rows,
        f.columns,
    )
}
fn matvec_child(case: &str) {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(65536).unwrap();
    let mut f = matvec_fixture(&context, case);
    if case == "matvec_bounds" {
        matvec_bounds(&device, &mut f);
    }
    let result = matvec_call(&mut f);
    if MATVEC_EXECUTION_FAILURES.contains(&case) {
        check_matvec_error(case, result.unwrap_err());
    } else {
        result.unwrap();
        matvec_success(&device, &mut f);
    }
    if MATVEC_POISON.contains(&case) {
        matvec_poison_refusals(&mut f);
        release_poisoned_fixture(f);
        context.close().unwrap();
        check_poison_trace(case);
        return;
    }
    let dimensions = (f.rows, f.columns);
    drop(f);
    check_matvec_close(case, context.close());
    check_matvec_trace(case, dimensions);
}
fn matvec_bounds(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    f.out.copy_from(&vec![0x99; f.rows * 4]).unwrap();
    check_matvec_dimensions(f);
    check_matvec_foreign(device, f);
    check_matvec_lengths(f);
    assert!(!trace().iter().any(|r| r.stage == "load"));
    let mut untouched = vec![0; f.rows * 4];
    f.out.copy_to(&mut untouched).unwrap();
    assert_eq!(untouched, vec![0x99; f.rows * 4]);
}
fn check_matvec_dimensions(f: &mut MatvecFixture<'_>) {
    let before = trace().len();
    let charged = f.context.allocated_bytes();
    let dimensions = [
        (0, f.columns),
        (f.rows, 0),
        (u32::MAX as usize + 1, f.columns),
        (f.rows, u32::MAX as usize + 1),
        (usize::MAX, usize::MAX),
        (1, f.columns),
        (f.rows, 1),
    ];
    for (m, n) in dimensions {
        assert!(f.context.matvec_f32(&f.a, &f.b, &mut f.out, m, n).is_err());
    }
    assert_eq!(trace().len(), before);
    assert_eq!(f.context.allocated_bytes(), charged);
}
fn check_matvec_foreign(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    use leleka_cuda_driver::Error;
    let foreign = device.create_context(65536).unwrap();
    let a = foreign.allocate(f.a.len()).unwrap();
    let b = foreign.allocate(f.b.len()).unwrap();
    let mut out = foreign.allocate(f.out.len()).unwrap();
    let before = trace().len();
    assert_eq!(
        f.context
            .matvec_f32(&a, &f.b, &mut f.out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(
        f.context
            .matvec_f32(&f.a, &b, &mut f.out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(
        f.context
            .matvec_f32(&f.a, &f.b, &mut out, f.rows, f.columns),
        Err(Error::ContextMismatch)
    );
    assert_eq!(trace().len(), before);
    drop((a, b, out));
    foreign.close().unwrap();
}
fn check_matvec_lengths(f: &mut MatvecFixture<'_>) {
    for slot in 0..3 {
        let exact = [f.a.len(), f.b.len(), f.out.len()][slot];
        for bytes in [exact - 1, exact + 1, exact + 4] {
            check_matvec_bad_length(f, slot, bytes);
        }
    }
}
fn check_matvec_bad_length(f: &mut MatvecFixture<'_>, slot: usize, bytes: usize) {
    let mut bad = f.context.allocate(bytes).unwrap();
    let before = trace().len();
    let charged = f.context.allocated_bytes();
    let error = match slot {
        0 => f
            .context
            .matvec_f32(&bad, &f.b, &mut f.out, f.rows, f.columns),
        1 => f
            .context
            .matvec_f32(&f.a, &bad, &mut f.out, f.rows, f.columns),
        _ => f
            .context
            .matvec_f32(&f.a, &f.b, &mut bad, f.rows, f.columns),
    };
    assert_eq!(error, Err(leleka_cuda_driver::Error::InvalidMatvecShape));
    assert_eq!(trace().len(), before);
    assert_eq!(f.context.allocated_bytes(), charged);
}
fn check_matvec_error(case: &str, error: leleka_cuda_driver::Error) {
    use leleka_cuda_driver::Error;
    let expected = MATVEC_ERRORS
        .iter()
        .find(|r| r.0 == case)
        .map(|r| r.1)
        .unwrap_or(&[]);
    assert_eq!(
        cuda_errors(&error),
        expected.iter().map(|&s| (s, 700)).collect::<Vec<_>>()
    );
    match case {
        "matvec_null_load" => assert_eq!(error, Error::InvalidDriverValue("cuModuleLoadData")),
        "matvec_null_function" => {
            assert_eq!(error, Error::InvalidDriverValue("cuModuleGetFunction"))
        }
        "matvec_wrong_pop" => assert_eq!(error, Error::UnexpectedContext),
        _ => (),
    }
}
fn matvec_poison_refusals(f: &mut MatvecFixture<'_>) {
    use leleka_cuda_driver::Error;
    let before = trace().len();
    assert_eq!(matvec_call(f), Err(Error::ContextPoisoned));
    assert_eq!(
        f.context.vector_add_f32(&f.a, &f.b, &mut f.out),
        Err(Error::ContextPoisoned)
    );
    assert!(matches!(f.context.allocate(4), Err(Error::ContextPoisoned)));
    assert_eq!(
        f.a.copy_from(&f32_bytes(&f.matrix)),
        Err(Error::ContextPoisoned)
    );
    assert_eq!(
        f.b.copy_to(&mut vec![0; f.columns * 4]),
        Err(Error::ContextPoisoned)
    );
    assert_eq!(f.context.synchronize(), Err(Error::ContextPoisoned));
    assert_eq!(trace().len(), before);
}
fn release_poisoned_fixture(f: MatvecFixture<'_>) {
    let churn: Vec<_> = (0..2048).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
    std::hint::black_box(&churn);
    let before = trace().len();
    let poison = Err(leleka_cuda_driver::Error::ContextPoisoned);
    assert_eq!(f.a.release(), poison);
    assert_eq!(f.b.release(), poison);
    assert_eq!(f.out.release(), poison);
    assert_eq!(trace().len(), before);
}
fn check_poison_trace(case: &str) {
    let rows = trace();
    assert!(!rows.iter().any(|r| r.stage == "free"));
    assert_eq!(
        rows.iter().filter(|r| r.stage == "unload").count(),
        usize::from(case == "matvec_lookup_unload")
    );
    if case.contains("sync") {
        assert!(
            rows.iter()
                .any(|r| r.stage == "pending_matvec" && r.bytes == 3)
        );
    }
    check_launch_sync(&rows);
}
fn matvec_success(device: &leleka_cuda_driver::Device<'_>, f: &mut MatvecFixture<'_>) {
    if f.case == "matvec_cache" {
        matvec_call(f).unwrap();
    }
    if f.case.contains("interleave") || f.case.starts_with("matvec_both_") {
        matvec_interleave(f);
    }
    let expected = matvec_oracle(
        &f.matrix,
        if f.case == "matvec_same_input" {
            &f.matrix
        } else {
            &f.vector
        },
    );
    let mut actual = vec![0; f.rows * 4];
    f.out.copy_to(&mut actual).unwrap();
    check_f32_output(&actual, &expected);
    let mut unchanged = vec![0; f.a.len()];
    f.a.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.matrix));
    let mut unchanged = vec![0; f.b.len()];
    f.b.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, f32_bytes(&f.vector));
    if f.case == "matvec_contexts" {
        matvec_second_context(device, f, &expected);
    }
}
fn matvec_interleave(f: &mut MatvecFixture<'_>) {
    let mut add_out = f.context.allocate(f.rows * 4).unwrap();
    f.context
        .vector_add_f32(&f.out, &f.out, &mut add_out)
        .unwrap();
    matvec_call(f).unwrap();
    if f.case == "matvec_interleave_reverse" {
        f.context
            .vector_add_f32(&f.out, &f.out, &mut add_out)
            .unwrap();
    }
}
fn matvec_second_context(
    device: &leleka_cuda_driver::Device<'_>,
    f: &MatvecFixture<'_>,
    expected: &[f32],
) {
    let second = device.create_context(65536).unwrap();
    let mut x = second.allocate(f.a.len()).unwrap();
    let mut y = second.allocate(f.b.len()).unwrap();
    let mut z = second.allocate(f.out.len()).unwrap();
    x.copy_from(&f32_bytes(&f.matrix)).unwrap();
    y.copy_from(&f32_bytes(&f.vector)).unwrap();
    second
        .matvec_f32(&x, &y, &mut z, f.rows, f.columns)
        .unwrap();
    let mut actual = vec![0; f.rows * 4];
    z.copy_to(&mut actual).unwrap();
    check_f32_output(&actual, expected);
    drop((x, y, z));
    second.close().unwrap();
}
fn check_matvec_close(case: &str, closed: leleka_cuda_driver::Result<()>) {
    use leleka_cuda_driver::Error;
    let operation = if case.contains("unload") && case != "matvec_lookup_unload" {
        Some("cuModuleUnload")
    } else if case.contains("pop") && !case.contains("wrong") {
        Some("cuCtxPopCurrent_v2")
    } else if case.contains("push") && case != "matvec_push" {
        Some("cuCtxPushCurrent_v2")
    } else if case == "matvec_close_destroy" {
        Some("cuCtxDestroy_v2")
    } else {
        None
    };
    if case.contains("wrong_pop") {
        assert_eq!(closed, Err(Error::UnexpectedContext));
    } else if let Some(operation) = operation {
        let mut expected = vec![(operation, 700)];
        if case == "matvec_unload_destroy" {
            expected.push(("cuCtxDestroy_v2", 700));
        }
        assert_eq!(cuda_errors(&closed.unwrap_err()), expected);
    } else {
        closed.unwrap();
    }
}
fn check_matvec_trace(case: &str, dimensions: (usize, usize)) {
    let rows = trace();
    check_launch_sync(&rows);
    if !MATVEC_EXECUTION_FAILURES.contains(&case) {
        check_matvec_cache_trace(case, dimensions, &rows);
    }
    if case.starts_with("matvec_both_") {
        check_matvec_both_cleanup(case, &rows);
    }
    if case.contains("interleave") {
        let order: Vec<_> = rows
            .iter()
            .filter(|r| ["unload_add", "unload_matvec"].contains(&r.stage.as_str()))
            .map(|r| r.stage.as_str())
            .collect();
        assert_eq!(order, ["unload_add", "unload_matvec"]);
    }
    if !["matvec_close_destroy", "matvec_unload_destroy"].contains(&case) {
        let last = rows
            .iter()
            .rev()
            .find(|r| r.stage == "destroy" && r.code == 0)
            .unwrap();
        assert_eq!(last.current, 0x11);
        assert_eq!(last.live, 0);
        assert_eq!(last.charged, 0);
    }
}
fn check_matvec_cache_trace(case: &str, (m, n): (usize, usize), rows: &[Row]) {
    let modules = if case == "matvec_contexts"
        || case.contains("interleave")
        || case.starts_with("matvec_both_")
    {
        2
    } else {
        1
    };
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "load" && r.code == 0)
            .count(),
        modules
    );
    assert_eq!(
        rows.iter()
            .filter(|r| r.stage == "lookup" && r.code == 0)
            .count(),
        modules
    );
    check_matvec_geometry((m, n), rows);
    let launches = matvec_launch_count(case);
    assert_eq!(
        rows.iter().filter(|r| r.stage == "launch").count(),
        launches
    );
}
fn matvec_launch_count(case: &str) -> usize {
    if case == "matvec_interleave_reverse" {
        4
    } else if case.contains("interleave") || case.starts_with("matvec_both_") {
        3
    } else if ["matvec_cache", "matvec_contexts"].contains(&case) {
        2
    } else {
        1
    }
}
fn check_matvec_geometry((m, n): (usize, usize), rows: &[Row]) {
    assert!(
        rows.iter()
            .filter(|r| r.stage == "matvec_rows")
            .all(|r| r.bytes == m)
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "matvec_columns")
            .all(|r| r.bytes == n)
    );
    assert!(
        rows.iter()
            .filter(|r| r.stage == "geometry")
            .all(|r| r.bytes == m.div_ceil(128))
    );
}

fn check_matvec_both_cleanup(case: &str, rows: &[Row]) {
    assert_eq!(rows.iter().filter(|r| r.stage == "module_add").count(), 1);
    assert_eq!(
        rows.iter().filter(|r| r.stage == "module_matvec").count(),
        1
    );
    let attempts = rows.iter().filter(|r| r.stage == "unload").count();
    let expected = if case.ends_with("matvec") {
        if case.contains("push") { 1 } else { 2 }
    } else if case.contains("push") {
        0
    } else {
        1
    };
    assert_eq!(
        attempts, expected,
        "fault suppresses unsafe later slot unload"
    );
}
fn check_launch_sync(rows: &[Row]) {
    assert!(!rows.iter().any(|r| {
        [
            "unsafe_pending_free",
            "unsafe_pending_unload",
            "stack_arguments",
        ]
        .contains(&r.stage.as_str())
    }));
    for (i, _) in rows.iter().enumerate().filter(|(_, r)| r.stage == "launch") {
        assert_eq!(
            rows[i + 1..]
                .iter()
                .take_while(|r| r.stage != "pop")
                .filter(|r| r.stage == "sync")
                .count(),
            1,
            "exactly one mandatory sync after each attempt"
        );
    }
}
