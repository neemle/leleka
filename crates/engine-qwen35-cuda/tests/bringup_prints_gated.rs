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
const LOOKBACK: usize = 20;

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

/// The file starts with an inner `#![cfg(test)]`-like attribute.
fn has_inner_cfg_test(text: &str) -> bool {
    let marks = ["#![cfg(test)]", "#![cfg(all(test"];
    text.lines().take(40).map(str::trim_start).any(|l| marks.iter().any(|m| l.starts_with(m)))
}

/// The module name of a `mod name;` declaration line, with or without a visibility.
fn declared_module(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let prefixes = ["pub(crate) mod ", "pub(super) mod ", "pub mod ", "mod "];
    let rest = prefixes.iter().find_map(|prefix| trimmed.strip_prefix(prefix))?;
    rest.strip_suffix(';')
}

/// The attribute block of the declaration at `index`: the lines above it up to the previous item (rustfmt splits a long
/// `cfg(all(...))` over several lines).
fn attribute_block(lines: &[&str], index: usize) -> String {
    let mut start = index;
    while start > 0 && index - start < 12 {
        let previous = lines[start - 1].trim();
        let ends_item = previous.ends_with(';') || previous.ends_with('{') || previous.ends_with('}');
        if previous.is_empty() || ends_item || previous.starts_with("//") {
            break;
        }
        start -= 1;
    }
    lines[start..index].join(" ")
}

/// The attributes gate the module on `cfg(test)`, `cfg(all(test, ..))` or `cfg(any(test, ..))`.
fn gates_on_test(attributes: &str) -> bool {
    let squeezed: String = attributes.split_whitespace().collect();
    ["cfg(test)", "cfg(all(test", "cfg(any(test"].iter().any(|gate| squeezed.contains(gate))
}

/// The files of a test-only module declared at `index` of `file`: `name.rs`, `name/mod.rs` and a `#[path]` target.
fn gated_files(file: &Path, name: &str, attributes: &str) -> Vec<PathBuf> {
    let dir = file.parent().unwrap();
    let mut files = vec![dir.join(format!("{name}.rs")), dir.join(name).join("mod.rs")];
    // `#[path = "other_name.rs"] mod name;`
    if let Some(path) = attributes.split("#[path = \"").nth(1).and_then(|rest| rest.split('"').next()) {
        files.push(dir.join(path));
    }
    files
}

/// Files that only exist in test builds: declared as `mod name;` right after a `#[cfg(test)]`-like attribute, or marked `#![cfg(test)]`.
fn test_only(files: &[PathBuf]) -> Vec<PathBuf> {
    let mut gated = Vec::new();
    for file in files {
        let text = fs::read_to_string(file).unwrap_or_default();
        if has_inner_cfg_test(&text) {
            gated.push(file.clone());
        }
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let Some(name) = declared_module(line) else { continue };
            let attributes = attribute_block(&lines, index);
            if gates_on_test(&attributes) {
                gated.extend(gated_files(file, name, &attributes));
            }
        }
    }
    gated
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
            .position(|(i, l)| l.trim() == "#[cfg(test)]" && lines.get(i + 1).is_some_and(|n| n.trim_start().starts_with("mod ")))
            .unwrap_or(lines.len());
        for (index, line) in lines.iter().enumerate().take(end) {
            let Some(column) = ["eprintln!(", "eprint!(", "println!("].iter().filter_map(|m| line.find(m).map(|c| c + m.len())).min() else { continue };
            let Some(literal) = first_literal(&lines, index, column) else { continue };
            if !(literal.starts_with("DBG") || literal.starts_with("PROBE")) {
                continue;
            }
            let from = index.saturating_sub(LOOKBACK);
            let context = lines[from..=index].join("\n");
            if !GUARDS.iter().any(|guard| context.contains(guard)) {
                bad.push(format!("{}:{}: {}", file.strip_prefix(root).unwrap_or(file).display(), index + 1, line.trim()));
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
    let total: usize = files
        .iter()
        .map(|f| fs::read_to_string(f).unwrap_or_default().matches("DBG").count())
        .sum();
    assert!(total > 20, "only {total} DBG mentions: is the source path wrong?");
    let lines = ["    eprintln!(\"DBG x {}\", 1);", "    eprintln!(", "        \"PROBE y\","];
    assert_eq!(first_literal(&lines, 0, 14).as_deref(), Some("DBG x {}\", 1"));
    assert_eq!(first_literal(&lines, 1, 14).as_deref(), Some("PROBE y\","));
}
