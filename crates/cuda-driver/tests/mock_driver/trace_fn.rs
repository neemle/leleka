//! Moved out of the parent module by STRA-338: fn trace, fn valid_context_trace, fn cuda_errors, fn run_fixture_case, fn scenario_command, fn scenario_failure ....

#[allow(unused_imports)]
use super::*;

pub(super) fn trace() -> Vec<Row> {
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
pub(super) fn valid_context_trace(rows: &[Row]) {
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

pub(super) fn cuda_errors(error: &leleka_cuda_driver::Error) -> Vec<(&'static str, i32)> {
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
pub(super) fn run_fixture_case(root: &std::path::Path, scenario: &str) {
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
pub(super) fn scenario_command(root: &std::path::Path, scenario: &str) -> Command {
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
pub(super) fn scenario_failure(scenario: &str) -> Option<&str> {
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
pub(super) fn configure_faults(command: &mut Command, scenario: &str) {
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
pub(super) fn bootstrap_load_failure(case: &str) {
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
pub(super) fn bootstrap_child(case: &str) {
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
pub(super) fn bootstrap_create(device: &leleka_cuda_driver::Device<'_>, case: &str) -> bool {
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
pub(super) fn bootstrap_early_fault(context: &leleka_cuda_driver::Context<'_>, case: &str) -> bool {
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
pub(super) fn bootstrap_allocation_bounds(context: &leleka_cuda_driver::Context<'_>) {
    let before = trace().len();
    assert!(context.allocate(0).is_err());
    assert!(context.allocate(17).is_err());
    assert!(context.allocate(usize::MAX).is_err());
    assert_eq!(trace().len(), before);
}
pub(super) fn bootstrap_buffer_path(context: &leleka_cuda_driver::Context<'_>, case: &str) -> [u8; 8] {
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
pub(super) fn bootstrap_buffer_bounds(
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
