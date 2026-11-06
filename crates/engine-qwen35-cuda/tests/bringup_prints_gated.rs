//! Production serving prints nothing of the bring-up diagnostics.
//!
//! Every `eprintln!("DBG ...")` / `eprintln!("PROBE ...")` in the production code of `leleka-engine-qwen35-cuda` and `leleka-cuda-driver` must be
//! silent unless somebody asked for it: through `bringup_trace!` (`LELEKA_BRINGUP_TRACE`), or under a dedicated opt-in switch of its
//! own (`LELEKA_SERVE_PROFILE`, `LELEKA_SPEC_TRACE`, `LELEKA_SEED_TRACE`, `LELEKA_TRACE_PLE`, ...), which the print has to sit
//! behind within a few lines. Test-only modules (the `#[ignore]`d GPU smokes, whose output is their evidence) are exempt.
//!
//! This reads the sources; it does not execute anything and needs no GPU. It exists so that a new unguarded `DBG` line cannot slip
//! into a release unnoticed (the review that gated the existing ones is in `docs/port-remaining.md`).
use std::{
    fs,
    path::{Path, PathBuf},
};

/// A print counts as guarded when one of these appears on its line or within [`LOOKBACK`] lines above it.
const GUARDS: &[&str] = &[
    "bringup_trace",
    "diagnostics.",
    "enabled()",
    "stats_enabled",
    "trace_enabled",
    "trace_ple()",
    "trace_residual()",
    "trace_logprobs()",
    "LELEKA_SEED_TRACE",
    "seed_coverage_trace",
    "window_clock",
    "gpu_profile.is_empty()",
];
const LOOKBACK: usize = 30;

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Files that only exist in test builds: declared as `mod name;` right after a `#[cfg(test)]`-like attribute, or marked `#![cfg(test)]`.
fn test_only(files: &[PathBuf]) -> Vec<PathBuf> {
    let mut gated = Vec::new();
    for file in files {
        let text = fs::read_to_string(file).unwrap_or_default();
        if text
            .lines()
            .take(40)
            .any(|l| l.trim_start().starts_with("#![cfg(test)]") || l.trim_start().starts_with("#![cfg(all(test"))
        {
            gated.push(file.clone());
        }
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let declared = trimmed
                .strip_prefix("pub(crate) mod ")
                .or_else(|| trimmed.strip_prefix("pub(super) mod "))
                .or_else(|| trimmed.strip_prefix("pub mod "))
                .or_else(|| trimmed.strip_prefix("mod "));
            let Some(name) = declared.and_then(|rest| rest.strip_suffix(';')) else { continue };
            // the attribute block of the declaration: the lines above it up to the previous item (rustfmt splits a long `cfg(all(...))` over several lines)
            let mut start = index;
            while start > 0 && index - start < 12 {
                let previous = lines[start - 1].trim();
                if previous.is_empty()
                    || previous.ends_with(';')
                    || previous.ends_with('{')
                    || previous.ends_with('}')
                    || previous.starts_with("//")
                {
                    break;
                }
                start -= 1;
            }
            let above = lines[start..index].join(" ");
            let squeezed: String = above.split_whitespace().collect();
            if squeezed.contains("cfg(test)") || squeezed.contains("cfg(all(test") || squeezed.contains("cfg(any(test")
            {
                let dir = file.parent().unwrap();
                gated.push(dir.join(format!("{name}.rs")));
                gated.push(dir.join(name).join("mod.rs"));
                // `#[path = "other_name.rs"] mod name;`
                if let Some(path) = above.split("#[path = \"").nth(1).and_then(|rest| rest.split('"').next()) {
                    gated.push(dir.join(path));
                }
            }
        }
    }
    descend(&mut gated);
    gated
}

/// The children of a test-only file are test-only too: every `mod name;` it declares (split modules, `#[path]` ones included).
fn descend(gated: &mut Vec<PathBuf>) {
    let mut next = 0;
    while next < gated.len() {
        let file = gated[next].clone();
        next += 1;
        let Ok(text) = fs::read_to_string(&file) else { continue };
        let Some(dir) = file.parent() else { continue };
        let own = file.file_stem().map(|stem| dir.join(stem)).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let trimmed = line.trim_start();
            let declared = trimmed
                .strip_prefix("pub(crate) mod ")
                .or_else(|| trimmed.strip_prefix("pub(super) mod "))
                .or_else(|| trimmed.strip_prefix("pub mod "))
                .or_else(|| trimmed.strip_prefix("mod "));
            let Some(name) = declared.and_then(|rest| rest.strip_suffix(';')) else { continue };
            let mut candidates =
                vec![own.join(format!("{name}.rs")), own.join(name).join("mod.rs"), dir.join(format!("{name}.rs"))];
            if let Some(path) = lines[..index]
                .iter()
                .rev()
                .take(3)
                .find_map(|l| l.trim().strip_prefix("#[path = \"").and_then(|r| r.split('"').next()))
            {
                candidates.push(dir.join(path));
            }
            for candidate in candidates {
                if candidate.is_file() && !gated.contains(&candidate) {
                    gated.push(candidate);
                }
            }
        }
    }
}

/// The first string literal of the macro call starting at `at` in `lines`, or `None`.
fn first_literal(lines: &[&str], at: usize, column: usize) -> Option<String> {
    let mut text = String::from(&lines[at][column..]);
    for line in lines.iter().skip(at + 1).take(2) {
        text.push(' ');
        text.push_str(line);
    }
    let start = text.find('"')? + 1;
    Some(text[start..].chars().take(12).collect())
}

fn findings(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    for crate_dir in ["crates/engine-qwen35-cuda/src", "crates/cuda-driver/src"] {
        rust_files(&root.join(crate_dir), &mut files);
    }
    let exempt = test_only(&files);
    let mut bad = Vec::new();
    for file in &files {
        if exempt.contains(file) {
            continue;
        }
        let text = fs::read_to_string(file).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        // from the first `#[cfg(test)] mod tests` on, the rest of the file is test code
        let end = lines
            .iter()
            .enumerate()
            .position(|(i, l)| {
                l.trim() == "#[cfg(test)]" && lines.get(i + 1).is_some_and(|n| n.trim_start().starts_with("mod "))
            })
            .unwrap_or(lines.len());
        for (index, line) in lines.iter().enumerate().take(end) {
            let Some(column) =
                ["eprintln!(", "eprint!(", "println!("].iter().filter_map(|m| line.find(m).map(|c| c + m.len())).min()
            else {
                continue;
            };
            let Some(literal) = first_literal(&lines, index, column) else { continue };
            if !(literal.starts_with("DBG") || literal.starts_with("PROBE")) {
                continue;
            }
            let from = index.saturating_sub(LOOKBACK);
            let context = lines[from..=index].join("\n");
            if !GUARDS.iter().any(|guard| context.contains(guard)) {
                bad.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(root).unwrap_or(file).display(),
                    index + 1,
                    line.trim()
                ));
            }
        }
    }
    bad
}

#[test]
fn every_production_dbg_or_probe_print_is_behind_a_switch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bad = findings(&root);
    assert!(
        bad.is_empty(),
        "these DBG/PROBE prints fire without LELEKA_BRINGUP_TRACE or a switch of their own; route them through bringup_trace! (or add the switch to GUARDS if it is a real opt-in):\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_scan_sees_the_prints_it_is_meant_to_guard() {
    // A scan that finds nothing would pass forever: make sure it reads the files and recognises both shapes.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    rust_files(&root.join("crates/engine-qwen35-cuda/src"), &mut files);
    let total: usize = files.iter().map(|f| fs::read_to_string(f).unwrap_or_default().matches("DBG").count()).sum();
    assert!(total > 20, "only {total} DBG mentions: is the source path wrong?");
    let lines = ["    eprintln!(\"DBG x {}\", 1);", "    eprintln!(", "        \"PROBE y\","];
    assert_eq!(first_literal(&lines, 0, 14).as_deref(), Some("DBG x {}\", 1"));
    assert_eq!(first_literal(&lines, 1, 14).as_deref(), Some("PROBE y\","));
}
