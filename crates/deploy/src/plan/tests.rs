//! Unit tests of the deployment plan: which steps `up` plans for the expert profile, for an install, and how the
//! mode is resolved, over a finished host by default.

use super::*;
use crate::{
    cli::{Command, Environment, parse},
    facts::{Gpu, Memory},
    layout::Dirs,
};

fn options(extra: &[&str]) -> UpOptions {
    let mut args: Vec<String> = vec![
        "up".into(),
        "--assets".into(),
        "/data/leleka".into(),
        "--state-dir".into(),
        "/var/lib/leleka/state".into(),
        "--prefix".into(),
        "/opt/leleka".into(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    match parse(
        &args,
        &Environment {
            root: true,
            home: None,
            var: crate::env_settings::nothing,
        },
    )
    .unwrap()
    {
        Command::Up(options) => options,
        _ => unreachable!(),
    }
}

fn test_gpu(gpu_name: &str, sm: u32) -> Gpu {
    Gpu {
        index: 0,
        name: gpu_name.into(),
        driver: "595.99.02".into(),
        vram_total_mib: if sm == 120 { 32607 } else { 16384 },
        vram_free_mib: if sm == 120 { 32000 } else { 15500 },
        sm: Some(sm),
    }
}

fn run_config_of(profile: &Result<Profile, String>, opts: &UpOptions) -> Option<RunConfig> {
    profile.as_ref().ok().map(|p| {
        RunConfig::new(
            &opts.dirs,
            opts.ports.clone(),
            0,
            p.clone(),
            BTreeMap::new(),
        )
    })
}

fn context(opts: UpOptions, mode: Mode, gpu_name: &str, sm: u32) -> Context {
    let paths = opts.dirs.paths();
    let gpu = test_gpu(gpu_name, sm);
    let facts = finished_host(gpu.clone());
    let profile = resolve(opts.profile.as_deref(), Some(&gpu));
    let expert_profile = expert_state(&profile, &opts);
    let needs = Needs {
        shard_bytes_missing: 83_617_662_656,
        kar_bytes_missing: ARCHIVE_BYTES * 12 / 10,
        expert_profile,
        ..Needs::default()
    };
    let config = run_config_of(&profile, &opts);
    let report = profile.as_ref().ok().map(|p| evaluate(&facts, p, &needs));
    Context {
        service_user: "leleka".into(),
        bin_src: "/src/bin".into(),
        manifest: None,
        profile,
        mode,
        facts,
        paths,
        config,
        report,
        needs,
        opts,
    }
}

/// A server host with the GPU, every library, tool and binary, and the three directories with room.
fn finished_host(gpu: Gpu) -> Facts {
    let mut facts = Facts {
        os: "linux".into(),
        arch: "x86_64".into(),
        gpus: vec![gpu],
        memory: Memory {
            total: 128 << 30,
            available: 100 << 30,
            swap_total: 0,
        },
        root: true,
        systemd_system: true,
        proc_fd: true,
        memfd_ok: true,
        ..Facts::default()
    };
    add_libraries_tools_binaries_and_dirs(&mut facts);
    facts
}

/// The three CUDA libraries, the tools, every binary, and the three directories with room.
fn add_libraries_tools_binaries_and_dirs(facts: &mut Facts) {
    facts
        .libs
        .insert("libcublas.so.12".into(), Some("/x/libcublas.so.12".into()));
    facts.libs.insert(
        "libcublasLt.so.12".into(),
        Some("/x/libcublasLt.so.12".into()),
    );
    facts
        .libs
        .insert("libcuda.so.1".into(), Some("/x/libcuda.so.1".into()));
    for tool in ["curl", "tar", "xz", "systemctl"] {
        facts.tools.insert(tool.into(), true);
    }
    for name in BINARIES {
        facts.binaries.insert(name.into(), true);
    }
    for key in ["assets", "state", "prefix"] {
        facts.dirs.insert(
            key.into(),
            crate::facts::DirFact {
                path: format!("/{key}").into(),
                free_bytes: Some(2 << 40),
                fs_type: Some("ext4".into()),
            },
        );
    }
}

/// A finished host by default: the pinned table is in place (tests of the other states set `needs.expert_profile`).
fn expert_state(profile: &Result<Profile, String>, opts: &UpOptions) -> Option<ExpertProfileState> {
    profile
        .as_ref()
        .ok()
        .filter(|p| p.expert_profile.is_some())
        .map(|_| {
            if opts.no_expert_tier {
                ExpertProfileState::OptedOut
            } else {
                ExpertProfileState::Valid
            }
        })
}

fn state_of<'a>(steps: &'a [Step], id: &str) -> &'a StepState {
    &steps.iter().find(|s| s.id == id).unwrap().state
}

fn expert_step(extra: &[&str], state: ExpertProfileState) -> StepState {
    let mut ctx = context(
        options(extra),
        Mode::Foreground,
        "NVIDIA GeForce RTX 5090",
        120,
    );
    ctx.needs.expert_profile = Some(state);
    let steps = plan_steps(
        &ctx,
        &FsState {
            binaries_source_ok: true,
            ..FsState::default()
        },
    );
    state_of(&steps, "expert-profile").clone()
}

mod expert_profile_steps;
mod install_steps;
mod mode_resolution;
