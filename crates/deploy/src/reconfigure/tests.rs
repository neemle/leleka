//! Unit tests of `leleka reconfigure`: the plan for a changed setting on a big host, the recording of the change, and
//! the ranges each setting accepts.

use super::*;
use crate::{config::Ports, facts::Memory, layout::Dirs, profile::KarSource};
use std::collections::BTreeMap;

fn gpu(total: u64, free: u64) -> Gpu {
    Gpu {
        index: 0,
        name: "NVIDIA GeForce RTX 5090".into(),
        driver: "595.99".into(),
        vram_total_mib: total,
        vram_free_mib: free,
        sm: Some(120),
    }
}

fn host(cores: u32, ram_gib: u64, avail_gib: u64, gpus: Vec<Gpu>) -> Facts {
    Facts {
        cpu_cores: cores,
        memory: Memory {
            total: ram_gib * GIB,
            available: avail_gib * GIB,
            swap_total: 0,
        },
        gpus,
        ..Facts::default()
    }
}

/// The server as `leleka up` left it (no preset): the dedicated profile of the RTX 5090.
fn server_config() -> RunConfig {
    let dirs = Dirs {
        prefix: "/opt/leleka".into(),
        state: "/var/lib/leleka/state".into(),
        assets: "/data".into(),
    };
    let ports = Ports {
        api: "127.0.0.1:8081".into(),
        engine: "127.0.0.1:18766".into(),
        daemon: "127.0.0.1:18080".into(),
    };
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    // the tests describe the full copy; the shipped profile is `ple_only`
    profile.memfd_extents = crate::profile::MemfdExtents::Full;
    // `up` resolved the dedicated preset's worker count into the environment
    let env = BTreeMap::from([(CPU_WORKERS_ENV.to_owned(), "15".to_owned())]);
    let mut config = RunConfig::new(&dirs, ports, 0, profile.clone(), env);
    config.base_profile = Some(profile);
    config
}

fn request(budget: Option<u64>, preset: Option<Preset>, settings: Value) -> Request {
    Request {
        id: "t".into(),
        gpu_budget_gib: budget,
        preset,
        settings: settings.as_object().cloned().unwrap_or_default(),
        persist: false,
    }
}

fn big_host() -> Facts {
    host(32, 121, 100, vec![gpu(32607, 32100)])
}

/// `plan` on the big server host with the archive resident, for a budget and a preset and no other setting.
fn plan_on_big_host(
    config: &RunConfig,
    budget: Option<u64>,
    preset: Option<Preset>,
) -> Result<Planned, String> {
    plan(
        config,
        &request(budget, preset, json!({})),
        &big_host(),
        true,
    )
}

mod planning;
mod recording;
mod settings_ranges;
