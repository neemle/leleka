#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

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
    let scenarios = [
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
    ];
    for scenario in scenarios {
        let path = root.join(format!("trace-{scenario}"));
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "fixture_child", "--ignored", "--nocapture"])
            .env("LELEKA_CUDA_CASE", scenario)
            .env("MOCK_CUDA_TRACE", &path)
            .env_remove("MOCK_CUDA_FAIL")
            .env_remove("MOCK_CUDA_WRONG_POP")
            .env_remove("MOCK_CUDA_NULL_LOAD")
            .env_remove("MOCK_CUDA_NULL_FUNCTION")
            .env_remove("MOCK_CUDA_VECTOR");
        if scenario.starts_with("vector_") {
            command.env("MOCK_CUDA_VECTOR", "1");
        }
        command.env(
            "LD_LIBRARY_PATH",
            root.join(if scenario.starts_with("missing") {
                scenario
            } else {
                "complete"
            }),
        );
        let failure = match scenario {
            "vector_load" => Some("load"),
            "vector_lookup" => Some("lookup"),
            "vector_launch" => Some("launch"),
            "vector_sync" => Some("sync:3"),
            "vector_launch_sync" => Some("launch,sync:3"),
            "vector_launch_sync_pop" => Some("launch,sync:3,pop:7"),
            "vector_pop" => Some("pop:7"),
            "vector_unload" => Some("unload"),
            "vector_lookup_unload" => Some("lookup,unload"),
            "vector_close_pop" => Some("pop:14"),
            "vector_close_destroy" => Some("destroy"),
            "vector_push" => Some("push:6"),
            other if other.starts_with("vector_") => None,
            "create_pop" => Some("pop"),
            "pop" => Some("pop:2"),
            "sync_htod" => Some("sync"),
            "sync_dtoh" => Some("sync:2"),
            "htod_sync" => Some("htod,sync"),
            "dtoh_sync" => Some("dtoh,sync:2"),
            "success" | "bounds" | "missing" | "wrong_pop" | "operation_wrong_pop" => None,
            "context_sync" => Some("sync"),
            other => Some(other),
        };
        if let Some(failure) = failure {
            command.env("MOCK_CUDA_FAIL", failure);
        }
        if ["wrong_pop", "operation_wrong_pop"].contains(&scenario) {
            command.env(
                "MOCK_CUDA_WRONG_POP",
                if scenario == "wrong_pop" { "1" } else { "2" },
            );
        }
        if scenario == "vector_wrong_pop" {
            command.env("MOCK_CUDA_WRONG_POP", "7");
        }
        if scenario == "vector_null_load" {
            command.env("MOCK_CUDA_NULL_LOAD", "1");
        }
        if scenario == "vector_null_function" {
            command.env("MOCK_CUDA_NULL_FUNCTION", "1");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "scenario {scenario}\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        println!("synthetic CPU ELF scenario {scenario}: PASS");
    }
}

#[test]
#[ignore = "invoked only by isolated_cpu_elf_matrix with synthetic library"]
fn fixture_child() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").unwrap(), "1");
    let case = std::env::var("LELEKA_CUDA_CASE").unwrap();
    if case.starts_with("vector_") {
        vector_child(&case);
        return;
    }
    if case.starts_with("missing") || ["init", "version"].contains(&case.as_str()) {
        let error = Driver::load()
            .err()
            .expect("missing ABI/init/version must fail");
        if case.starts_with("missing") {
            let symbol = case.strip_prefix("missing_").unwrap_or("cuMemcpyDtoH_v2");
            assert!(
                matches!(error,leleka_cuda_driver::Error::MissingSymbol(actual) if actual==symbol)
            );
        }
        let rows = trace();
        if case.starts_with("missing") {
            assert!(rows.is_empty(), "symbol resolution must precede init");
        } else {
            assert!(rows.iter().any(|row| row.stage == case && row.code == 700));
        }
        return;
    }
    let driver = Driver::load().unwrap();
    assert_eq!(driver.version(), 13000);
    if case == "device" {
        assert!(driver.device(0).is_err());
        return;
    }
    assert!(driver.device(-1).is_err());
    let device = driver.device(0).unwrap();
    if case == "bounds" {
        let before = trace().len();
        assert!(device.create_context(0).is_err());
        assert!(device.create_context(usize::MAX).is_err());
        assert_eq!(trace().len(), before);
    }
    if ["create", "create_pop", "wrong_pop"].contains(&case.as_str()) {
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
        return;
    }
    let context = device.create_context(16).unwrap();
    assert_eq!(context.budget_bytes(), 16);
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(trace().last().unwrap().current, 0x11);
    if ["alloc", "push", "pop", "operation_wrong_pop"].contains(&case.as_str()) {
        assert!(context.allocate(8).is_err());
        if ["pop", "operation_wrong_pop"].contains(&case.as_str()) {
            let before = trace().len();
            assert!(context.allocate(8).is_err());
            assert!(context.synchronize().is_err());
            assert_eq!(trace().len(), before, "poison must reject native work");
        } else {
            assert_eq!(context.allocated_bytes(), 0);
        }
        drop(context);
        valid_context_trace(&trace());
        return;
    }
    if case == "context_sync" {
        assert!(context.synchronize().is_err());
        drop(context);
        valid_context_trace(&trace());
        return;
    }
    if case == "bounds" {
        let before = trace().len();
        assert!(context.allocate(0).is_err());
        assert!(context.allocate(17).is_err());
        assert!(context.allocate(usize::MAX).is_err());
        assert_eq!(trace().len(), before);
    }
    let mut buffer = context.allocate(8).unwrap();
    assert_eq!(buffer.len(), 8);
    assert_eq!(context.allocated_bytes(), 8);
    if case == "bounds" {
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
    let mut input = [0, 1, 2, 3, 0xff, 0x80, 0x55, 0xaa];
    let mut output = [0x99; 8];
    if ["htod", "sync_htod", "htod_sync"].contains(&case.as_str()) {
        let error = buffer.copy_from(&input).unwrap_err();
        let expected = match case.as_str() {
            "htod" => vec![("cuMemcpyHtoD_v2", 700)],
            "sync_htod" => vec![("cuCtxSynchronize", 700)],
            _ => vec![("cuMemcpyHtoD_v2", 700), ("cuCtxSynchronize", 700)],
        };
        assert_eq!(
            cuda_errors(&error),
            expected,
            "copy/completion errors retained in order"
        );
        input.fill(0);
        std::hint::black_box(input);
        if ["sync_htod", "htod_sync"].contains(&case.as_str()) {
            let before = trace().len();
            assert!(context.allocate(1).is_err());
            assert_eq!(trace().len(), before);
        }
    } else {
        buffer.copy_from(&input).unwrap();
        if ["dtoh", "sync_dtoh", "dtoh_sync"].contains(&case.as_str()) {
            let error = buffer.copy_to(&mut output).unwrap_err();
            let expected = match case.as_str() {
                "dtoh" => vec![("cuMemcpyDtoH_v2", 700)],
                "sync_dtoh" => vec![("cuCtxSynchronize", 700)],
                _ => vec![("cuMemcpyDtoH_v2", 700), ("cuCtxSynchronize", 700)],
            };
            assert_eq!(
                cuda_errors(&error),
                expected,
                "copy/completion errors retained in order"
            );
            assert_eq!(output, [0x99; 8], "failed copy must not publish staging");
            if ["sync_dtoh", "dtoh_sync"].contains(&case.as_str()) {
                let before = trace().len();
                assert!(context.synchronize().is_err());
                assert_eq!(trace().len(), before);
            }
        } else {
            buffer.copy_to(&mut output).unwrap();
            assert_eq!(output, input);
        }
    }
    if case == "free" {
        let error = buffer.release().unwrap_err();
        assert_eq!(cuda_errors(&error), vec![("cuMemFree_v2", 700)]);
        assert_eq!(context.allocated_bytes(), 8);
    } else if ["sync_htod", "sync_dtoh", "htod_sync", "dtoh_sync"].contains(&case.as_str()) {
        drop(buffer);
    } else {
        buffer.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
    if case == "destroy" {
        let error = context.close().unwrap_err();
        assert_eq!(cuda_errors(&error), vec![("cuCtxDestroy_v2", 700)]);
    } else if ["sync_htod", "sync_dtoh", "htod_sync", "dtoh_sync"].contains(&case.as_str()) {
        drop(context);
    } else {
        context.close().unwrap();
    }
    let rows = trace();
    if case == "sync_htod" {
        assert!(
            rows.iter()
                .any(|row| row.stage == "pending_htod" && row.code == 0 && row.bytes == 644),
            "delayed source retained original owned bytes after caller input changed"
        );
    }
    if case == "sync_dtoh" {
        assert!(
            rows.iter()
                .any(|row| row.stage == "pending_dtoh" && row.bytes == 8)
        );
        assert_eq!(
            output, [0x99; 8],
            "completion after failed sync must target retained staging, never caller output"
        );
    }
    if ["htod", "dtoh", "htod_sync", "dtoh_sync"].contains(&case.as_str()) {
        let copy = if case.starts_with("htod") {
            "htod"
        } else {
            "dtoh"
        };
        let index = rows
            .iter()
            .position(|row| row.stage == copy && row.code == 700)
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
    valid_context_trace(&rows);
    assert!(
        rows.iter().any(|row| row.stage == "destroy"),
        "owned context cleanup attempted"
    );
    assert!(
        !rows.iter().any(|row| row.stage == "unsafe_pending_free"),
        "pending copy device freed early"
    );
    for row in rows
        .iter()
        .filter(|row| row.stage == "alloc" && row.code == 0)
    {
        assert_eq!(row.bytes, 8);
        assert_eq!(row.charged, 8);
    }
    if !["destroy"].contains(&case.as_str()) {
        let destroyed = rows
            .iter()
            .rev()
            .find(|row| row.stage == "destroy" && row.code == 0)
            .unwrap();
        assert_eq!(destroyed.live, 0);
        assert_eq!(destroyed.charged, 0);
        assert_eq!(destroyed.current, 0x11);
    }
}

// Expected values and geometry are derived from FR-VADD-1..5 and the NVIDIA
// launch ABI, independent of the wrapper/PTX implementation. CPU mock results
// are host dataflow/ownership evidence only.
fn vector_child(case: &str) {
    use leleka_cuda_driver::Error;
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let count = case
        .strip_prefix("vector_")
        .unwrap()
        .parse::<usize>()
        .unwrap_or(129);
    let bytes = count * 4;
    let context = device.create_context(bytes * 4 + 16).unwrap();
    let mut a = context.allocate(bytes).unwrap();
    let mut b = context.allocate(bytes).unwrap();
    let mut out = context.allocate(bytes).unwrap();
    let av: Vec<f32> = (0..count)
        .map(|i| (i as i32 % 31 - 15) as f32 * 0.5)
        .collect();
    let bv: Vec<f32> = (0..count)
        .map(|i| (i as i32 % 23 - 11) as f32 * 0.25)
        .collect();
    let encode = |v: &[f32]| {
        v.iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<u8>>()
    };
    a.copy_from(&encode(&av)).unwrap();
    b.copy_from(&encode(&bv)).unwrap();
    if case == "vector_bounds" {
        let foreign = device.create_context(bytes * 3).unwrap();
        let foreign_input = foreign.allocate(bytes).unwrap();
        let short = context.allocate(4).unwrap();
        let odd = context.allocate(3).unwrap();
        let mut odd_out = context.allocate(3).unwrap();
        let before = trace().len();
        assert!(matches!(
            context.vector_add_f32(&foreign_input, &b, &mut out),
            Err(Error::ContextMismatch)
        ));
        assert!(context.vector_add_f32(&a, &short, &mut out).is_err());
        assert!(context.vector_add_f32(&odd, &odd, &mut odd_out).is_err());
        assert_eq!(trace().len(), before, "validation before ABI mutation");
        drop((foreign_input, short, odd, odd_out));
        foreign.close().unwrap();
    }
    let result = if case == "vector_same_input" {
        context.vector_add_f32(&a, &a, &mut out)
    } else {
        context.vector_add_f32(&a, &b, &mut out)
    };
    let execution_failure = [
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
    ]
    .contains(&case);
    if execution_failure {
        let error = result.unwrap_err();
        let expected = match case {
            "vector_load" => vec![("cuModuleLoadData", 700)],
            "vector_lookup" => vec![("cuModuleGetFunction", 700)],
            "vector_lookup_unload" => vec![("cuModuleGetFunction", 700), ("cuModuleUnload", 700)],
            "vector_launch" => vec![("cuLaunchKernel", 700)],
            "vector_sync" => vec![("cuCtxSynchronize", 700)],
            "vector_launch_sync" => vec![("cuLaunchKernel", 700), ("cuCtxSynchronize", 700)],
            "vector_launch_sync_pop" => vec![
                ("cuLaunchKernel", 700),
                ("cuCtxSynchronize", 700),
                ("cuCtxPopCurrent_v2", 700),
            ],
            "vector_pop" => vec![("cuCtxPopCurrent_v2", 700)],
            "vector_push" => vec![("cuCtxPushCurrent_v2", 700)],
            _ => vec![],
        };
        assert_eq!(cuda_errors(&error), expected);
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
        if [
            "vector_sync",
            "vector_launch_sync",
            "vector_launch_sync_pop",
            "vector_pop",
            "vector_wrong_pop",
            "vector_lookup_unload",
        ]
        .contains(&case)
        {
            let before = trace().len();
            assert!(context.vector_add_f32(&a, &b, &mut out).is_err());
            assert!(context.allocate(4).is_err());
            assert!(a.copy_from(&encode(&av)).is_err());
            assert!(context.synchronize().is_err());
            assert_eq!(trace().len(), before, "poison admits zero native work");
            // Encourage allocator reuse before containment reads pending args.
            let churn: Vec<_> = (0..1024).map(|_| Box::new([0xdeadbeefu64; 8])).collect();
            std::hint::black_box(churn);
        }
    } else {
        result.unwrap();
        if case == "vector_cache" {
            context.vector_add_f32(&a, &b, &mut out).unwrap();
        }
        let mut output = vec![0; bytes];
        out.copy_to(&mut output).unwrap();
        let expected: Vec<_> = av
            .iter()
            .zip(if case == "vector_same_input" {
                &av
            } else {
                &bv
            })
            .map(|(a, b)| (a + b).to_bits())
            .collect();
        let actual: Vec<_> = output
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_ne_bytes(*v))
            .collect();
        assert_eq!(actual, expected, "independent exact finite f32 reference");
        let mut unchanged = vec![0; bytes];
        a.copy_to(&mut unchanged).unwrap();
        assert_eq!(unchanged, encode(&av));
        b.copy_to(&mut unchanged).unwrap();
        assert_eq!(unchanged, encode(&bv));
        if case == "vector_contexts" {
            let second = device.create_context(bytes * 3).unwrap();
            let mut x = second.allocate(bytes).unwrap();
            let mut y = second.allocate(bytes).unwrap();
            let mut z = second.allocate(bytes).unwrap();
            x.copy_from(&encode(&av)).unwrap();
            y.copy_from(&encode(&bv)).unwrap();
            second.vector_add_f32(&x, &y, &mut z).unwrap();
            z.copy_to(&mut output).unwrap();
            assert_eq!(
                output,
                encode(&av.iter().zip(&bv).map(|(a, b)| a + b).collect::<Vec<_>>())
            );
            drop((x, y, z));
            second.close().unwrap();
        }
    }
    drop((a, b, out));
    let closed = context.close();
    match case {
        "vector_unload" => assert_eq!(
            cuda_errors(&closed.unwrap_err()),
            vec![("cuModuleUnload", 700)]
        ),
        "vector_close_pop" => assert_eq!(
            cuda_errors(&closed.unwrap_err()),
            vec![("cuCtxPopCurrent_v2", 700)]
        ),
        "vector_close_destroy" => assert_eq!(
            cuda_errors(&closed.unwrap_err()),
            vec![("cuCtxDestroy_v2", 700)]
        ),
        _ => closed.unwrap(),
    }
    let rows = trace();
    assert!(!rows.iter().any(|r| {
        [
            "unsafe_pending_free",
            "unsafe_pending_unload",
            "stack_arguments",
        ]
        .contains(&r.stage.as_str())
    }));
    let expected_modules = if case == "vector_contexts" { 2 } else { 1 };
    if !["vector_load", "vector_null_load", "vector_push"].contains(&case) {
        assert_eq!(
            rows.iter()
                .filter(|r| r.stage == "load" && r.code == 0)
                .count(),
            expected_modules
        );
    }
    if !execution_failure {
        assert_eq!(
            rows.iter()
                .filter(|r| r.stage == "lookup" && r.code == 0)
                .count(),
            expected_modules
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
    for stage in ["load", "lookup", "unload", "launch"] {
        for row in rows.iter().filter(|r| r.stage == stage && r.code == 0) {
            assert!([0x22, 0x23].contains(&row.current));
            assert_eq!(row.depth, 1);
        }
    }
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
