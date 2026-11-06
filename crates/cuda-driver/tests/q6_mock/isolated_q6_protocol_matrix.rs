//! Tests of q6_mock by topic (moved out of the test file by STRA-338): isolated_q6_protocol_matrix.

#[allow(unused_imports)]
use super::*;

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
