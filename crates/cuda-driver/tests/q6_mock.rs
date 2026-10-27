#![cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
use leleka_cuda_driver::{Driver, Error, Q5KProjectionShape, Q6KProjectionShape};
use std::{fs, path::PathBuf, process::Command};
#[derive(Debug)]
struct Row {
    stage: String,
    code: i32,
    current: usize,
    depth: usize,
    charged: usize,
    bytes: usize,
}
fn trace() -> Vec<Row> {
    fs::read_to_string(std::env::var("MOCK_CUDA_TRACE").unwrap())
        .unwrap_or_default()
        .lines()
        .map(|l| {
            let v: Vec<_> = l.split_whitespace().collect();
            assert_eq!(v.len(), 7);
            Row {
                stage: v[0].into(),
                code: v[1].parse().unwrap(),
                current: v[2].parse().unwrap(),
                depth: v[3].parse().unwrap(),
                charged: v[5].parse().unwrap(),
                bytes: v[6].parse().unwrap(),
            }
        })
        .collect()
}
fn count(rows: &[Row], name: &str) -> usize {
    rows.iter().filter(|r| r.stage == name).count()
}
fn driver_codes(e: &Error) -> Vec<i32> {
    match e {
        Error::Driver { code, .. } => vec![*code],
        Error::Multiple { primary, secondary } => {
            let mut c = driver_codes(primary);
            c.extend(driver_codes(secondary));
            c
        }
        _ => vec![],
    }
}
const CASES: &[&str] = &[
    "success",
    "cache_partition",
    "small_tail",
    "large_boundary",
    "bounds",
    "sizes",
    "context",
    "budget",
    "nan",
    "inf",
    "sum_overflow",
    "load",
    "first_lookup",
    "second_lookup",
    "second_alloc",
    "status_init",
    "status_read",
    "quant_all_fail",
    "null_module",
    "null_function",
    "quant_launch",
    "projection_launch",
    "quant_sync",
    "projection_sync",
    "quant_restore",
    "projection_restore",
    "free",
    "unload",
];
#[test]
#[ignore = "isolated CPU ELF protocol fixture only, no GPU arithmetic claim"]
fn isolated_q6_protocol_matrix() {
    assert_eq!(
        std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(),
        Ok("1")
    );
    let root = PathBuf::from(std::env::var("LELEKA_CUDA_Q6_MOCK_ROOT").unwrap());
    assert!(root.is_absolute());
    for case in CASES {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "q6_fixture_child", "--ignored", "--nocapture"])
            .env("LELEKA_Q6_CASE", case)
            .env("MOCK_CUDA_TRACE", root.join(format!("trace-q6-{case}")))
            .env("LD_LIBRARY_PATH", root.join("q6"))
            .env("MOCK_CUDA_VECTOR", "1")
            .env_remove("MOCK_CUDA_FAIL")
            .env_remove("MOCK_CUDA_Q6_FAIL")
            .env_remove("MOCK_CUDA_NULL_LOAD")
            .env_remove("MOCK_CUDA_NULL_FUNCTION");
        match *case {
            "load" | "free" | "unload" => {
                c.env("MOCK_CUDA_FAIL", case);
            }
            "first_lookup" => {
                c.env("MOCK_CUDA_FAIL", "lookup:1");
            }
            "second_alloc" => {
                c.env("MOCK_CUDA_FAIL", "alloc:5");
            }
            "status_init" => {
                c.env("MOCK_CUDA_FAIL", "htod:4");
            }
            "status_read" => {
                c.env("MOCK_CUDA_FAIL", "dtoh:1");
            }
            "quant_all_fail" => {
                c.env("MOCK_CUDA_Q6_FAIL", "quant_launch,quant_sync,quant_restore");
            }
            "second_lookup" => {
                c.env("MOCK_CUDA_FAIL", "lookup:2");
            }
            "null_module" => {
                c.env("MOCK_CUDA_NULL_LOAD", "1");
            }
            "null_function" => {
                c.env("MOCK_CUDA_NULL_FUNCTION", "1");
            }
            v if v.starts_with("quant_") || v.starts_with("projection_") => {
                c.env("MOCK_CUDA_Q6_FAIL", v);
            }
            _ => {}
        }
        let out = c.output().unwrap();
        fs::write(root.join(format!("q6-{case}.stdout")), &out.stdout).unwrap();
        fs::write(root.join(format!("q6-{case}.stderr")), &out.stderr).unwrap();
        assert!(
            out.status.success(),
            "{case}\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        println!("Q6_MOCK PASS {case}");
    }
}
#[test]
#[ignore = "only invoked by isolated_q6_protocol_matrix"]
fn q6_fixture_child() {
    assert_eq!(
        std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(),
        Ok("1")
    );
    let case = std::env::var("LELEKA_Q6_CASE").unwrap();
    assert!(CASES.contains(&case.as_str()));
    let (m, n) = match case.as_str() {
        "small_tail" => (5, 512),
        "large_boundary" => (3, 1024),
        _ => (1, 256),
    };
    let wb = m * (n / 256) * 210;
    let xb = n * 4;
    let ob = m * 4;
    let resident = wb + xb + ob;
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device
        .create_context(if case == "budget" { resident } else { 16384 })
        .unwrap();
    let mut w = ctx.allocate(wb).unwrap();
    w.copy_from(&vec![0; wb]).unwrap();
    let mut x = ctx.allocate(xb).unwrap();
    let mut input = vec![0; xb];
    let v = match case.as_str() {
        "nan" => f32::NAN,
        "inf" => f32::INFINITY,
        "sum_overflow" => 4096.0,
        _ => 1.0,
    };
    for word in input.as_chunks_mut::<4>().0.iter_mut() {
        word.copy_from_slice(&v.to_le_bytes());
    }
    x.copy_from(&input).unwrap();
    let mut y = ctx.allocate(ob).unwrap();
    let sentinel = vec![0xa5; ob];
    y.copy_from(&sentinel).unwrap();
    let before = trace().len();
    let shape = Q6KProjectionShape {
        rows: m,
        columns: n,
    };
    if case == "cache_partition" {
        let mut q5w = ctx.allocate(176).unwrap();
        q5w.copy_from(&[0; 176]).unwrap();
        ctx.q5_k_q8_1(
            &q5w,
            &x,
            &mut y,
            Q5KProjectionShape {
                rows: m,
                columns: n,
            },
        )
        .unwrap();
        ctx.q6_k_q8_1(&w, &x, &mut y, shape).unwrap();
        ctx.q5_k_q8_1(
            &q5w,
            &x,
            &mut y,
            Q5KProjectionShape {
                rows: m,
                columns: n,
            },
        )
        .unwrap();
        ctx.q6_k_q8_1(&w, &x, &mut y, shape).unwrap();
        let rows = trace();
        assert_eq!(count(&rows, "module_q5"), 1);
        assert_eq!(count(&rows, "module_q6"), 1);
        assert_eq!(count(&rows, "q5_projection_complete"), 2);
        assert_eq!(count(&rows, "q6_projection_complete"), 2);
        q5w.release().unwrap();
        assert_eq!(ctx.allocated_bytes(), resident);
    } else if case == "bounds" {
        for shape in [
            Q6KProjectionShape {
                rows: 0,
                columns: 256,
            },
            Q6KProjectionShape {
                rows: 1,
                columns: 0,
            },
            Q6KProjectionShape {
                rows: 1,
                columns: 255,
            },
            Q6KProjectionShape {
                rows: 1,
                columns: 257,
            },
            Q6KProjectionShape {
                rows: usize::MAX,
                columns: 256,
            },
            Q6KProjectionShape {
                rows: 1,
                columns: usize::MAX,
            },
            Q6KProjectionShape {
                rows: i32::MAX as usize + 1,
                columns: 256,
            },
        ] {
            assert_eq!(
                ctx.q6_k_q8_1(&w, &x, &mut y, shape),
                Err(Error::InvalidQ6KProjectionShape)
            );
        }
        assert_eq!(
            trace().len(),
            before,
            "structural admission before native mutation"
        );
    } else if case == "sizes" {
        for which in 0..3 {
            let mut short = ctx
                .allocate(if which == 0 {
                    wb - 1
                } else if which == 1 {
                    xb - 1
                } else {
                    ob - 1
                })
                .unwrap();
            let mark = trace().len();
            let r = match which {
                0 => ctx.q6_k_q8_1(&short, &x, &mut y, shape),
                1 => ctx.q6_k_q8_1(&w, &short, &mut y, shape),
                _ => ctx.q6_k_q8_1(&w, &x, &mut short, shape),
            };
            assert_eq!(r, Err(Error::InvalidQ6KProjectionShape));
            assert_eq!(trace().len(), mark);
            short.release().unwrap();
        }
    } else if case == "context" {
        let other = device.create_context(1024).unwrap();
        let otherx = other.allocate(xb).unwrap();
        let mark = trace().len();
        assert_eq!(
            ctx.q6_k_q8_1(&w, &otherx, &mut y, shape),
            Err(Error::ContextMismatch)
        );
        assert_eq!(
            ctx.q6_k_q8_1(
                &w,
                &otherx,
                &mut y,
                Q6KProjectionShape {
                    rows: 0,
                    columns: 0
                }
            ),
            Err(Error::ContextMismatch)
        );
        assert_eq!(trace().len(), mark);
        otherx.release().unwrap();
        other.close().unwrap();
    } else {
        let result = ctx.q6_k_q8_1(&w, &x, &mut y, shape);
        match case.as_str() {
            "success" | "small_tail" | "large_boundary" => {
                result.unwrap();
                assert_eq!(ctx.allocated_bytes(), resident);
                ctx.q6_k_q8_1(&w, &x, &mut y, shape).unwrap();
                let rows = trace();
                assert_eq!(count(&rows, "module_q6"), 1);
                assert_eq!(count(&rows, "lookup_quant"), 1);
                assert_eq!(count(&rows, "lookup_projection"), 1);
                assert_eq!(count(&rows, "q6_quant_complete"), 2);
                assert_eq!(count(&rows, "q6_projection_complete"), 2);
                assert!(
                    rows.iter()
                        .filter(|r| r.stage == "q6_projection_launch")
                        .all(|r| r.bytes == if n < 1024 { m.div_ceil(4) } else { m })
                );
            }
            "budget" => {
                assert_eq!(result, Err(Error::BudgetExceeded));
                assert_eq!(trace().len(), before);
            }
            "nan" | "inf" | "sum_overflow" => {
                assert_eq!(result, Err(Error::InvalidQ8Activation));
                assert_eq!(ctx.allocated_bytes(), resident);
                assert_eq!(count(&trace(), "q6_projection_launch"), 0);
                ctx.synchronize().unwrap();
            }
            "unload" => {
                result.unwrap();
            }
            "null_module" | "null_function" => {
                assert!(matches!(result, Err(Error::InvalidDriverValue(_))));
                assert_eq!(count(&trace(), "q6_projection_launch"), 0);
            }
            "quant_sync" | "projection_sync" | "quant_restore" | "projection_restore"
            | "quant_all_fail" => {
                let codes = driver_codes(&result.unwrap_err());
                if case == "quant_all_fail" {
                    assert_eq!(codes, [700, 700, 700]);
                } else {
                    assert!(codes.contains(&700));
                }
                assert!(
                    ctx.allocated_bytes() > resident,
                    "uncertain scratch stays charged"
                );
                let mark = trace().len();
                assert_eq!(
                    ctx.q6_k_q8_1(
                        &w,
                        &x,
                        &mut y,
                        Q6KProjectionShape {
                            rows: 0,
                            columns: 0
                        }
                    ),
                    Err(Error::ContextPoisoned)
                );
                assert_eq!(ctx.synchronize(), Err(Error::ContextPoisoned));
                assert_eq!(trace().len(), mark);
            }
            _ => {
                assert!(driver_codes(&result.unwrap_err()).contains(&700));
                if case == "quant_all_fail" {
                    unreachable!();
                }
                assert_eq!(
                    count(&trace(), "q6_projection_launch"),
                    if case == "projection_launch" || case == "free" {
                        1
                    } else {
                        0
                    }
                );
                if case != "free" && case != "unload" {
                    assert_eq!(ctx.allocated_bytes(), resident);
                }
            }
        }
    }
    let poisoned = [
        "quant_sync",
        "quant_all_fail",
        "projection_sync",
        "quant_restore",
        "projection_restore",
    ]
    .contains(&case.as_str());
    if !poisoned {
        if [
            "bounds",
            "sizes",
            "context",
            "budget",
            "nan",
            "inf",
            "sum_overflow",
            "load",
            "first_lookup",
            "second_lookup",
            "second_alloc",
            "status_init",
            "status_read",
            "quant_all_fail",
            "null_module",
            "null_function",
            "quant_launch",
        ]
        .contains(&case.as_str())
        {
            let mut data = vec![0; ob];
            y.copy_to(&mut data).unwrap();
            assert_eq!(data, sentinel, "refusal did not publish output");
        }
        let mut data = vec![0; xb];
        x.copy_to(&mut data).unwrap();
        assert_eq!(data, input);
        w.release().unwrap();
        x.release().unwrap();
        y.release().unwrap();
    } else {
        drop(w);
        drop(x);
        drop(y);
    }
    if case == "quant_all_fail" {
        let failed = trace()
            .into_iter()
            .filter(|r| r.code == 700)
            .map(|r| r.stage)
            .collect::<Vec<_>>();
        assert_eq!(failed, ["launch", "sync", "pop"]);
    }
    let close = ctx.close();
    if case == "unload" {
        assert!(driver_codes(&close.unwrap_err()).contains(&700));
    } else {
        close.unwrap();
    }
    let rows = trace();
    assert_eq!(
        count(&rows, "destroy"),
        if case == "context" { 2 } else { 1 }
    );
    assert_eq!(count(&rows, "unsafe_q6_pending_free"), 0);
    assert_eq!(count(&rows, "unsafe_pending_unload"), 0);
    if !poisoned {
        assert_eq!(rows.last().unwrap().charged, 0);
        for r in rows.iter().filter(|r| r.stage == "pop" && r.code == 0) {
            assert_eq!(r.current, 0x11);
            assert_eq!(r.depth, 0);
        }
    }
    println!("Q6_CHILD {case} owned_cleanup=consumed numeric_proof=mock_only");
}
