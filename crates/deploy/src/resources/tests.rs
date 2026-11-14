//! Unit tests of the resource presets: the plan per preset and worker count, how it fits the host RAM, and the Windows
//! presets, on the 5090 server and the 3080 laptop profiles.

use super::*;
use crate::facts::Memory;
use crate::profile::SPARSE_MEMFD_BYTES_ESTIMATE;

fn gpu(total: u64, free: u64) -> Gpu {
    Gpu {
        index: 0,
        name: "gpu".into(),
        driver: "595.1".into(),
        vram_total_mib: total,
        vram_free_mib: free,
        sm: Some(120),
    }
}

fn host(cores: u32, ram_gib: u64, avail_gib: u64) -> Facts {
    Facts {
        cpu_cores: cores,
        memory: Memory {
            total: ram_gib * GIB,
            available: avail_gib * GIB,
            swap_total: 0,
        },
        ..Facts::default()
    }
}

/// The full-copy form of the server profile (the shipped profile is `ple_only`; the tests below build that explicitly).
fn server() -> Profile {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.memfd_extents = crate::profile::MemfdExtents::Full;
    profile
}
fn laptop() -> Profile {
    Profile::builtin("rtx3080-16g").unwrap()
}

/// The plan of the full-copy server profile on the 5090 with 32100 MiB free.
fn server_plan(facts: &Facts, preset: Preset) -> ResourcePlan {
    compute(facts, Some(&gpu(32607, 32100)), &server(), preset)
}

mod presets_and_workers;
mod ram_fit;
mod windows_presets;
