//! The CUDA libraries: cuBLAS 12 (found, downloadable or missing) and the driver library.

use super::{Check, Facts, Level, Needs, check, pass};

/// The file names the engine loads on this OS: (cuBLAS, cuBLASLt, CUDA driver library).
fn library_names(windows: bool) -> (&'static str, &'static str, &'static str) {
    if windows {
        ("cublas64_12.dll", "cublasLt64_12.dll", "nvcuda.dll")
    } else {
        ("libcublas.so.12", "libcublasLt.so.12", "libcuda.so.1")
    }
}

pub(super) fn check_cublas(facts: &Facts, needs: &Needs, checks: &mut Vec<Check>) {
    let windows = facts.os == "windows";
    let (blas_name, blas_lt_name, _) = library_names(windows);
    let blas = facts.lib("libcublas.so.12");
    let blas_lt = facts.lib("libcublasLt.so.12");
    checks.push(match (blas, blas_lt) {
        (Some(path), Some(_)) => pass(
            "cublas",
            "cuBLAS 12",
            format!("{blas_name} and {blas_lt_name} found ({})", path.display()),
        ),
        _ if needs.may_install_cublas => {
            cublas_download(facts, needs, windows, (blas.is_none(), blas_lt.is_none()))
        }
        _ => cublas_missing(windows),
    });
}

/// cuBLAS is missing but the pinned redistributable will be downloaded; `absent` is (cuBLAS, cuBLASLt).
fn cublas_download(facts: &Facts, needs: &Needs, windows: bool, absent: (bool, bool)) -> Check {
    let (blas_name, blas_lt_name, _) = library_names(windows);
    let missing: Vec<&str> = [(absent.0, blas_name), (absent.1, blas_lt_name)]
        .into_iter()
        .filter_map(|(is_absent, name)| is_absent.then_some(name))
        .collect();
    let tools_ok =
        (facts.tool("curl") || facts.tool("wget")) && facts.tool("tar") && facts.tool("xz");
    let tools_note = if tools_ok {
        ""
    } else {
        ", but curl/wget, tar and xz are required for that"
    };
    let fix = "apt install curl xz-utils (or pass --cublas-dir DIR with CUDA 12 cuBLAS), \
               or --no-install-cublas to supply it yourself";
    check(
        "cublas",
        if tools_ok { Level::Warn } else { Level::Fail },
        "cuBLAS 12",
        format!(
            "{} not found; the pinned NVIDIA redistributable (~{} MiB) will be downloaded into the prefix{tools_note}",
            missing.join(", "),
            needs.cublas_download_bytes / (1 << 20),
        ),
        Some(fix.into()),
    )
}

fn cublas_missing(windows: bool) -> Check {
    let (blas_name, blas_lt_name, _) = library_names(windows);
    let fix = if windows {
        "pass --cublas-dir DIR with the two CUDA 12 cuBLAS DLLs (from a CUDA 12.x toolkit's bin folder or the NVIDIA \
         libcublas 12.9.1.4 windows-x86_64 redistributable zip, spec node windows.md); \
         `leleka run` makes the engine's loader search that directory"
    } else {
        "pass --cublas-dir DIR (CUDA 12 cuBLAS), drop --no-install-cublas to let `up` download the pinned 12.9.1.4 \
         redistributable, or apt install libcublas12"
    };
    check(
        "cublas",
        Level::Fail,
        "cuBLAS 12",
        format!("{blas_name} / {blas_lt_name} not found; leleka-inference loads them by name"),
        Some(fix.into()),
    )
}

pub(super) fn check_libcuda(facts: &Facts, checks: &mut Vec<Check>) {
    let windows = facts.os == "windows";
    let (_, _, cuda_name) = library_names(windows);
    checks.push(match facts.lib("libcuda.so.1") {
        Some(path) => pass(
            "libcuda",
            "CUDA driver library",
            format!("{}", path.display()),
        ),
        None => check(
            "libcuda",
            Level::Warn,
            "CUDA driver library",
            format!("{cuda_name} was not found by the library search (the engine loads it)"),
            Some(libcuda_fix(facts, windows).into()),
        ),
    });
}

fn libcuda_fix(facts: &Facts, windows: bool) -> &'static str {
    if windows {
        "install the NVIDIA display driver (nvcuda.dll comes with it)"
    } else if facts.wsl {
        "WSL2 provides it in /usr/lib/wsl/lib; make sure that directory is not removed from the loader path"
    } else {
        "install the NVIDIA driver's libcuda (nvidia-utils / libnvidia-compute packages)"
    }
}
