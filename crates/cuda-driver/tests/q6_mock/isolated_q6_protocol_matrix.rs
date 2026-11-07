//! Tests of q6_mock by topic (moved out of the test file by STRA-338): isolated_q6_protocol_matrix.

#[allow(unused_imports)]
use super::*;
use std::path::Path;

/// Value of `MOCK_CUDA_FAIL` for the cases that inject a driver-level failure.
fn driver_failure(case: &str) -> Option<&str> {
    match case {
        "load" | "free" | "unload" => Some(case),
        "first_lookup" => Some("lookup:1"),
        "second_alloc" => Some("alloc:5"),
        "status_init" => Some("htod:4"),
        "status_read" => Some("dtoh:1"),
        "second_lookup" => Some("lookup:2"),
        _ => None,
    }
}

fn inject_failure(c: &mut Command, case: &str) {
    if let Some(fail) = driver_failure(case) {
        c.env("MOCK_CUDA_FAIL", fail);
    }
    match case {
        "quant_all_fail" => {
            c.env("MOCK_CUDA_Q6_FAIL", "quant_launch,quant_sync,quant_restore");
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
}

fn child_command(root: &Path, case: &str) -> Command {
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
    inject_failure(&mut c, case);
    c
}

#[test]
#[ignore = "isolated CPU ELF protocol fixture only, no GPU arithmetic claim"]
fn isolated_q6_protocol_matrix() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let root = PathBuf::from(std::env::var("LELEKA_CUDA_Q6_MOCK_ROOT").unwrap());
    assert!(root.is_absolute());
    for case in CASES {
        let out = child_command(&root, case).output().unwrap();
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
