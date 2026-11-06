//! Tests of mock_driver by topic (moved out of the test file by STRA-338): isolated_cpu_elf_matrix, fixture_child.

#[allow(unused_imports)]
use super::*;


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
