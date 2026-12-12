//! Production serving prints nothing of the bring-up diagnostics.
//!
//! Every `eprintln!("DBG ...")` / `eprintln!("PROBE ...")` in the production code of `leleka-engine-qwen35-cuda` and
//! `leleka-cuda-driver` must be silent unless somebody asked for it: through `bringup_trace!` (`LELEKA_BRINGUP_TRACE`),
//! or under a dedicated opt-in switch of its own (`LELEKA_SERVE_PROFILE`, `LELEKA_SPEC_TRACE`, `LELEKA_SEED_TRACE`,
//! `LELEKA_TRACE_PLE`, `LELEKA_TRACE_DRIVER_ERRORS` through `driver_errors_traced()`, ...), which the print has to sit
//! behind within a few lines. Test-only modules (the `#[ignore]`d GPU smokes, whose output is their evidence) are
//! exempt.
//!
//! This reads the sources; it does not execute anything and needs no GPU. It exists so that a new unguarded `DBG` line
//! cannot slip into a release unnoticed (the review that gated the existing ones is).
use std::{
    fs,
    path::{Path, PathBuf},
};

/// A print counts as guarded when one of these appears on its line or within [`LOOKBACK`] lines above it.
const GUARDS: &[&str] = &[
    "bringup_trace",
    // LELEKA_TRACE_DRIVER_ERRORS (or LELEKA_BRINGUP_TRACE): off unless set, `leleka-cuda-model/src/bringup_trace.rs`
    "driver_errors_traced",
    "diagnostics.",
    "enabled()",
    "stats_enabled",
    "stats_traced",
    "trace_enabled",
    "trace_rounds",
    "trace_ple()",
    "trace_residual",
    "trace_logprobs",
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

/// The module name of a `mod name;` declaration line (any visibility), or `None`.
fn declared_module(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let declared = trimmed
        .strip_prefix("pub(crate) mod ")
        .or_else(|| trimmed.strip_prefix("pub(super) mod "))
        .or_else(|| trimmed.strip_prefix("pub mod "))
        .or_else(|| trimmed.strip_prefix("mod "));
    declared.and_then(|rest| rest.strip_suffix(';'))
}

/// Whether the file marks itself as test-only (`#![cfg(test)]` near the top).
fn marked_cfg_test(text: &str) -> bool {
    text.lines()
        .take(40)
        .any(|l| l.trim_start().starts_with("#![cfg(test)]") || l.trim_start().starts_with("#![cfg(all(test"))
}

/// Whether a line ends the previous item, so the attribute block of a declaration starts below it.
fn ends_previous_item(previous: &str) -> bool {
    previous.is_empty()
        || previous.ends_with(';')
        || previous.ends_with('{')
        || previous.ends_with('}')
        || previous.starts_with("//")
}

/// The attribute block of the declaration at `index`: the lines above it up to the previous item (rustfmt splits a long
/// `cfg(all(...))` over several lines).
fn attribute_block(lines: &[&str], index: usize) -> String {
    let mut start = index;
    while start > 0 && index - start < 12 {
        if ends_previous_item(lines[start - 1].trim()) {
            break;
        }
        start -= 1;
    }
    lines[start..index].join(" ")
}

fn gates_test_only(above: &str) -> bool {
    let squeezed: String = above.split_whitespace().collect();
    squeezed.contains("cfg(test)") || squeezed.contains("cfg(all(test") || squeezed.contains("cfg(any(test")
}

/// The files a test-only `mod name;` declared in `file` can live in.
fn push_declared_files(gated: &mut Vec<PathBuf>, file: &Path, name: &str, above: &str) {
    let dir = file.parent().unwrap();
    gated.push(dir.join(format!("{name}.rs")));
    gated.push(dir.join(name).join("mod.rs"));
    // an ordinary child of `parent.rs` lives in `parent/name.rs`
    if let Some(stem) = file.file_stem() {
        gated.push(dir.join(stem).join(format!("{name}.rs")));
        gated.push(dir.join(stem).join(name).join("mod.rs"));
    }
    // `#[path = "other_name.rs"] mod name;`
    if let Some(path) = above.split("#[path = \"").nth(1).and_then(|rest| rest.split('"').next()) {
        gated.push(dir.join(path));
    }
}

/// Files that only exist in test builds: declared as `mod name;` right after a `#[cfg(test)]`-like attribute, or marked
/// `#![cfg(test)]`.
fn test_only(files: &[PathBuf]) -> Vec<PathBuf> {
    let mut gated = Vec::new();
    for file in files {
        let text = fs::read_to_string(file).unwrap_or_default();
        if marked_cfg_test(&text) {
            gated.push(file.clone());
        }
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let Some(name) = declared_module(line) else { continue };
            let above = attribute_block(&lines, index);
            if gates_test_only(&above) {
                push_declared_files(&mut gated, file, name, &above);
            }
        }
    }
    descend(&mut gated);
    gated
}

/// Where the child module `name` declared at `lines[index]` of a file in `dir` (own folder `own`) can live.
fn child_candidates(dir: &Path, own: &Path, lines: &[&str], index: usize, name: &str) -> Vec<PathBuf> {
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
    candidates
}

fn push_children(gated: &mut Vec<PathBuf>, file: &Path, text: &str) {
    let Some(dir) = file.parent() else { return };
    let own = file.file_stem().map(|stem| dir.join(stem)).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    for (index, line) in lines.iter().enumerate() {
        let Some(name) = declared_module(line) else { continue };
        for candidate in child_candidates(dir, &own, &lines, index, name) {
            if candidate.is_file() && !gated.contains(&candidate) {
                gated.push(candidate);
            }
        }
    }
}

/// The children of a test-only file are test-only too: every `mod name;` it declares (split modules, `#[path]` ones
/// included).
fn descend(gated: &mut Vec<PathBuf>) {
    let mut next = 0;
    while next < gated.len() {
        let file = gated[next].clone();
        next += 1;
        let Ok(text) = fs::read_to_string(&file) else { continue };
        push_children(gated, &file, &text);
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

/// Where the production part of a file ends: from the first `#[cfg(test)] mod tests` on, the rest is test code.
fn production_end(lines: &[&str]) -> usize {
    lines
        .iter()
        .enumerate()
        .position(|(i, l)| {
            l.trim() == "#[cfg(test)]" && lines.get(i + 1).is_some_and(|n| n.trim_start().starts_with("mod "))
        })
        .unwrap_or(lines.len())
}

/// Whether the line at `index` is a `DBG` / `PROBE` print with none of the [`GUARDS`] within [`LOOKBACK`] lines.
fn is_unguarded_print(lines: &[&str], index: usize) -> bool {
    let line = lines[index];
    let Some(column) =
        ["eprintln!(", "eprint!(", "println!("].iter().filter_map(|m| line.find(m).map(|c| c + m.len())).min()
    else {
        return false;
    };
    let Some(literal) = first_literal(lines, index, column) else { return false };
    if !(literal.starts_with("DBG") || literal.starts_with("PROBE")) {
        return false;
    }
    let from = index.saturating_sub(LOOKBACK);
    let context = lines[from..=index].join("\n");
    !GUARDS.iter().any(|guard| context.contains(guard))
}

fn unguarded_prints(root: &Path, file: &Path, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let end = production_end(&lines);
    let mut bad = Vec::new();
    for (index, line) in lines.iter().enumerate().take(end) {
        if is_unguarded_print(&lines, index) {
            bad.push(format!("{}:{}: {}", file.strip_prefix(root).unwrap_or(file).display(), index + 1, line.trim()));
        }
    }
    bad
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
        bad.extend(unguarded_prints(root, file, &text));
    }
    bad
}

#[test]
fn every_production_dbg_or_probe_print_is_behind_a_switch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bad = findings(&root);
    assert!(
        bad.is_empty(),
        "these DBG/PROBE prints fire without LELEKA_BRINGUP_TRACE or a switch of their own; \
         route them through bringup_trace! (or add the switch to GUARDS if it is a real opt-in):\n{}",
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
