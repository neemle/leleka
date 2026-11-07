//! Build identity for the start-up report `leleka-serve meta: build` (STRA-325). Records facts only; it changes no
//! code path.
//!
//! Emitted as compile-time environment values read by `src/serve_meta.rs`:
//!   LELEKA_BUILD_COMMIT    `git rev-parse HEAD`, or the env override `LELEKA_BUILD_COMMIT` (a build from an archive
//!                          without .git), else `unknown`
//!   LELEKA_BUILD_DIRTY     `1` when tracked files differ from HEAD (`git status --porcelain -uno`), `0` when not,
//!                          `unknown` without git (env override `LELEKA_BUILD_DIRTY`)
//!   LELEKA_BUILD_TARGET    the target triple (`TARGET`)
//!   LELEKA_BUILD_FEATURES  the cargo features of THIS crate, sorted, comma separated, `-` when none (`sm86` is the
//!                          only one)
//!   LELEKA_BUILD_PROFILE   the cargo profile (`PROFILE`: release or debug)
//! The git facts are those of the moment this script ran; it reruns when HEAD, the index or the sources of the
//! serving crates change. A binary that is going to be recorded as evidence is built from a clean checkout (the
//! report then says `dirty=0`).
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn token(value: &str) -> String {
    let cleaned: String = value.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')).collect();
    if cleaned.is_empty() { "unknown".to_owned() } else { cleaned }
}

fn emit_rerun_triggers() {
    println!("cargo:rerun-if-env-changed=LELEKA_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=LELEKA_BUILD_DIRTY");
    for path in ["HEAD", "index"] {
        if let Some(found) = git(&["rev-parse", "--git-path", path]) {
            println!("cargo:rerun-if-changed={found}");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../crates");
    println!("cargo:rerun-if-changed=../../desktop-core/src");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
}

fn build_dirty() -> String {
    match std::env::var("LELEKA_BUILD_DIRTY").ok().filter(|v| !v.is_empty()) {
        Some(value) => match value.as_str() {
            "0" | "1" => value,
            _ => "unknown".to_owned(),
        },
        None => match git(&["status", "--porcelain", "-uno"]) {
            Some(status) if status.is_empty() => "0".to_owned(),
            Some(_) => "1".to_owned(),
            None => "unknown".to_owned(),
        },
    }
}

fn build_features() -> String {
    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(key, _)| {
            key.strip_prefix("CARGO_FEATURE_").map(|name| name.to_ascii_lowercase().replace('_', "-"))
        })
        .collect();
    features.sort();
    if features.is_empty() { "-".to_owned() } else { features.join(",") }
}

fn main() {
    emit_rerun_triggers();

    let commit = std::env::var("LELEKA_BUILD_COMMIT")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| git(&["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".to_owned());
    let dirty = build_dirty();
    let features = build_features();

    println!("cargo:rustc-env=LELEKA_BUILD_COMMIT={}", token(&commit));
    println!("cargo:rustc-env=LELEKA_BUILD_DIRTY={dirty}");
    println!("cargo:rustc-env=LELEKA_BUILD_TARGET={}", token(&std::env::var("TARGET").unwrap_or_default()));
    println!("cargo:rustc-env=LELEKA_BUILD_FEATURES={features}");
    println!("cargo:rustc-env=LELEKA_BUILD_PROFILE={}", token(&std::env::var("PROFILE").unwrap_or_default()));
}
