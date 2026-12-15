//! The hosts a spawned `leleka up` is told it runs on (`LELEKA_TEST_HOST`), so its plan does not depend on the machine
//! the tests run on.

use serde_json::{Value, json};

/// The variable the `test-fakes` build of `leleka` reads in place of its own RAM, GPUs and free disk.
pub(crate) const VARIABLE: &str = "LELEKA_TEST_HOST";

const GIB: u64 = 1 << 30;

/// One idle RTX 5090 (32 GiB, sm_120), the card the server profile is written for.
pub(crate) fn rtx5090() -> Value {
    json!({
        "index": 0, "name": "NVIDIA GeForce RTX 5090", "driver": "595.71.05",
        "vram_total_mib": 32607, "vram_free_mib": 32100, "sm": 120
    })
}

/// One idle 16 GiB RTX 3080 laptop card (sm_86): too small for the server profile.
pub(crate) fn rtx3080_laptop() -> Value {
    json!({
        "index": 0, "name": "NVIDIA GeForce RTX 3080 Laptop GPU", "driver": "595.71.05",
        "vram_total_mib": 16384, "vram_free_mib": 15500, "sm": 86
    })
}

/// A host with 192 GiB of RAM (180 GiB available), the given cards and 2 TiB free in every directory.
pub(crate) fn big_host(gpus: &[Value]) -> String {
    host(192, 180, gpus)
}

/// A host like a hosted CI runner: 16 GiB of RAM (12 GiB available), the given cards and 2 TiB free.
pub(crate) fn small_host(gpus: &[Value]) -> String {
    host(16, 12, gpus)
}

fn host(total_gib: u64, available_gib: u64, gpus: &[Value]) -> String {
    json!({
        "memory": {"total": total_gib * GIB, "available": available_gib * GIB, "swap_total": 0},
        "gpus": gpus,
        "free_bytes": 2048 * GIB
    })
    .to_string()
}
