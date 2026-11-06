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

#[path = "q6_mock/isolated_q6_protocol_matrix.rs"]
mod isolated_q6_protocol_matrix;
#[path = "q6_mock/q6_fixture_child.rs"]
mod q6_fixture_child;
