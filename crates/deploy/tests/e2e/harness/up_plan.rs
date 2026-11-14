//! The `up` options and the healthy-host context that the flow tests plan against.

use super::Fixture;
use leleka_deploy::{
    cli::{Command, Environment, UpOptions, parse},
    facts::{DirFact, Gpu, Memory},
    plan::{Context, gather},
    preflight::evaluate,
};
use std::path::{Path, PathBuf};

/// `up` options of the 3080 profile with the expert tier switched off on purpose: the flow tests must not download
/// the real table. The tier itself is covered by `up_installs_the_expert_profile_offline_and_reports_it`.
pub(crate) fn up_options(
    fixture: &Fixture,
    bin_src: &Path,
    cublas: &Path,
    mtp: &Path,
    extra: &[&str],
) -> UpOptions {
    let mut all = vec!["--no-expert-tier"];
    all.extend_from_slice(extra);
    let sources = UpSources {
        bin_src,
        cublas,
        mtp,
    };
    up_options_with(fixture, sources, "rtx3080-16g", &all)
}

/// The places an `up` installs from: the binaries, the cuBLAS directory and the MTP pack.
#[derive(Clone, Copy)]
pub(crate) struct UpSources<'a> {
    pub(crate) bin_src: &'a Path,
    pub(crate) cublas: &'a Path,
    pub(crate) mtp: &'a Path,
}

pub(crate) fn up_options_with(
    fixture: &Fixture,
    sources: UpSources<'_>,
    profile: &str,
    extra: &[&str],
) -> UpOptions {
    let mut args = up_arguments(fixture, sources, profile);
    args.extend(extra.iter().map(|s| s.to_string()));
    match parse(
        &args,
        &Environment {
            root: false,
            home: Some(fixture.root.clone()),
            var: leleka_deploy::env_settings::nothing,
        },
    )
    .unwrap()
    {
        Command::Up(options) => options,
        _ => unreachable!(),
    }
}

/// The command line of an `up` that locates the fixture's directories, ports and sources.
fn up_arguments(fixture: &Fixture, sources: UpSources<'_>, profile: &str) -> Vec<String> {
    let port = |address: &str| address.rsplit(':').next().unwrap().to_owned();
    [
        "up".to_owned(),
        "--assets".to_owned(),
        fixture.dirs.assets.display().to_string(),
        "--state-dir".to_owned(),
        fixture.dirs.state.display().to_string(),
        "--prefix".to_owned(),
        fixture.dirs.prefix.display().to_string(),
        "--bin-src".to_owned(),
        sources.bin_src.display().to_string(),
        "--cublas-dir".to_owned(),
        sources.cublas.display().to_string(),
        "--mtp-pack".to_owned(),
        sources.mtp.display().to_string(),
        "--api-port".to_owned(),
        port(&fixture.ports.api),
        "--engine-port".to_owned(),
        port(&fixture.ports.engine),
        "--daemon-port".to_owned(),
        port(&fixture.ports.daemon),
        "--profile".to_owned(),
        profile.to_owned(),
        "--mode".to_owned(),
        "none".to_owned(),
    ]
    .to_vec()
}

/// A host that passes the preflight, whatever machine runs the test.
pub(crate) fn healthy_context(opts: &UpOptions) -> Context {
    let mut ctx = gather(opts, leleka_deploy::env_settings::nothing);
    let gpu = Gpu {
        index: 0,
        name: "NVIDIA GeForce RTX 3080 Laptop GPU".into(),
        driver: "617.42".into(),
        vram_total_mib: 16384,
        vram_free_mib: 15500,
        sm: Some(86),
    };
    set_healthy_facts(&mut ctx, gpu);
    ctx.needs.binary_has_sm86 = Some(true);
    let profile = ctx.profile.as_ref().unwrap().clone();
    ctx.report = Some(evaluate(&ctx.facts, &profile, &ctx.needs));
    assert!(
        !ctx.report.as_ref().unwrap().failed(),
        "{}",
        ctx.report.as_ref().unwrap().render()
    );
    ctx
}

fn set_healthy_facts(ctx: &mut Context, gpu: Gpu) {
    ctx.facts.os = "linux".into();
    ctx.facts.arch = "x86_64".into();
    ctx.facts.gpus = vec![gpu];
    ctx.facts.memory = Memory {
        total: 39 << 30,
        available: 37 << 30,
        swap_total: 0,
    };
    ctx.facts.proc_fd = true;
    ctx.facts.memfd_ok = true;
    ctx.facts.busy_ports.clear();
    ctx.facts.libs.insert(
        "libcuda.so.1".into(),
        Some("/usr/lib/wsl/lib/libcuda.so.1".into()),
    );
    for key in ["assets", "state", "prefix"] {
        ctx.facts.dirs.insert(
            key.into(),
            DirFact {
                path: PathBuf::from("/x"),
                free_bytes: Some(2 << 40),
                fs_type: Some("ext4".into()),
            },
        );
    }
}
