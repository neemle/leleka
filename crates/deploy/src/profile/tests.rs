//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn gpu(name: &str, sm: u32, mib: u64) -> Gpu {
    Gpu {
        index: 0,
        name: name.into(),
        driver: "595.99.02".into(),
        vram_total_mib: mib,
        vram_free_mib: mib,
        sm: Some(sm),
    }
}

fn sparse_server() -> Profile {
    Profile::builtin("rtx5090-32g").unwrap()
}

mod budget_arguments;
mod builtin_profiles;
mod selection;
mod sparse_memfd;
