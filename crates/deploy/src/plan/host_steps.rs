//! The plan steps that prepare the host: checks, directories, binaries, cuBLAS and the secrets.

use super::{
    BINARIES, CUBLAS_BYTES, CUBLAS_SHA256, CUBLAS_URL, CUBLAS_VERSION, Context, FsState, Step, StepState, step,
};

pub(super) fn preflight_step(ctx: &Context) -> Step {
    let state = match &ctx.report {
        Some(report) if report.failed() => StepState::Blocked(format!(
            "{} check(s) failed",
            report.count(crate::preflight::Level::Fail)
        )),
        Some(report) => StepState::Todo(format!(
            "{} warning(s)",
            report.count(crate::preflight::Level::Warn)
        )),
        None => StepState::Blocked(ctx.profile.as_ref().err().cloned().unwrap_or_default()),
    };
    let probes = if ctx.facts.os == "windows" {
        "nvidia-smi.exe, GlobalMemoryStatusEx, GetDiskFreeSpaceEx, DLL search, loopback ports"
    } else {
        "nvidia-smi, /proc/meminfo, statvfs, ldconfig, memfd_create"
    };
    step("preflight", "host checks", state, vec![probes.into()])
}

pub(super) fn layout_step(ctx: &Context, fs: &FsState) -> Step {
    let dirs = &ctx.opts.dirs;
    let state = if fs.dirs_exist {
        StepState::Done("present".into())
    } else {
        StepState::Todo("create state (0700), logs, run, stamps, assets".into())
    };
    step(
        "layout",
        "create directories",
        state,
        vec![format!(
            "mkdir -p {} {} {}",
            dirs.prefix.display(),
            dirs.state.display(),
            dirs.assets.display()
        )],
    )
}

pub(super) fn binaries_step(ctx: &Context, fs: &FsState) -> Step {
    let bin_dir = ctx.paths.bin_dir();
    let state = if !fs.binaries_source_ok {
        StepState::Blocked(format!(
            "not all of {} are in {} or {}",
            BINARIES.join(", "),
            ctx.bin_src.display(),
            bin_dir.display()
        ))
    } else if fs.binaries_current {
        StepState::Done(format!("{} is current", bin_dir.display()))
    } else {
        StepState::Todo(format!(
            "copy from {} (SHA-256 checked against MANIFEST.json when present)",
            ctx.bin_src.display()
        ))
    };
    step(
        "binaries",
        "install the six runtime binaries",
        state,
        vec![format!(
            "install {{{}}} -> {}",
            BINARIES.join(","),
            bin_dir.display()
        )],
    )
}

pub(super) fn cublas_step(ctx: &Context, fs: &FsState) -> Step {
    let windows = ctx.facts.os == "windows";
    let commands = if windows {
        Vec::new()
    } else {
        vec![
            format!("curl -fL -C - {CUBLAS_URL}  (sha256 {CUBLAS_SHA256})"),
            format!(
                "tar -xJf libcublas-{CUBLAS_VERSION}.tar.xz -> {}",
                ctx.paths.cublas_dir().display()
            ),
        ]
    };
    step(
        "cublas",
        "CUDA 12 cuBLAS for the PLE batch GEMM",
        cublas_state(ctx, fs, windows),
        commands,
    )
}

fn cublas_state(ctx: &Context, fs: &FsState, windows: bool) -> StepState {
    let opts = &ctx.opts;
    if fs.cublas_ready {
        StepState::Done(
            if windows {
                "cublas64_12.dll and cublasLt64_12.dll found"
            } else {
                "libcublas.so.12 and libcublasLt.so.12 found"
            }
            .into(),
        )
    } else if windows {
        StepState::Blocked(
            "cublas64_12.dll and cublasLt64_12.dll (CUDA 12.x) were not found; pass --cublas-dir DIR that holds \
             them (a CUDA 12 toolkit's bin folder, or the NVIDIA cuBLAS 12 redistributable)"
                .into(),
        )
    } else if opts.cublas_dir.is_some() {
        StepState::Blocked(
            "--cublas-dir does not contain libcublas.so.12 and libcublasLt.so.12".into(),
        )
    } else if opts.install_cublas {
        StepState::Todo(format!(
            "download the pinned {CUBLAS_VERSION} redistributable ({} MiB)",
            CUBLAS_BYTES >> 20
        ))
    } else {
        StepState::Blocked("missing and --no-install-cublas was given".into())
    }
}

pub(super) fn secrets_step(ctx: &Context, fs: &FsState) -> Step {
    let state = if fs.secrets_present {
        StepState::Done("runtime.env and api-key exist (never rotated)".into())
    } else {
        StepState::Todo("generate two tokens (0600) and run `strata-next api-key init`".into())
    };
    step(
        "secrets",
        "service tokens and API key",
        state,
        vec![format!(
            "{} api-key init --file {}",
            strata_next(ctx),
            ctx.paths.api_key().display()
        )],
    )
}

/// The path of the `strata-next` binary as the plan prints it in commands.
pub(super) fn strata_next(ctx: &Context) -> String {
    ctx.paths.bin("strata-next").display().to_string()
}
