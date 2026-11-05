//! The ranked expert-usage table (`data/expert-profile.bin`): provisioning, verification and the "expert tier ON/OFF" report.
//!
//! What the file is, and why it is shipped rather than generated
//! --------------------------------------------------------------
//! It is Strata's `STRP` v1 table: all 48 x 512 = 24,576 (layer, expert) pairs of the Qwen3.8-Flash-Next model, ranked by how
//! often a calibration workload routed to them, plus the inverse slot table (24 + 4 x 24,576 + 4 x 48 x 512 = 196,632 bytes).
//! `--expert-cache auto` fills the VRAM expert slots in that order (`engine/strata/tools/make_profile.py`, header comment).
//!
//! * It cannot be derived from the model weights: it is a routing statistic. Producing one means running the model on
//!   calibration prompts with `--dump-routing` and ranking the routed experts (`make_profile.py`, Python, offline). The
//!   upstream calibration set is not published; the file is a binary that upstream ships in its repository.
//! * A locally generated table is a different table. Placement of experts between the GPU and the CPU changes the rounding of
//!   the routed experts, so greedy output moves with it: the measured control (`docs/original-serve.md`, "placeholder-profile
//!   placement against upstream placement") is 0/6 identical outputs, 43 argmax flips in 1,660 rows (2.59 %), VRAM share 48 %
//!   against 90 %. Any other table needs its own quality gate; none exists, so the product pins the upstream bytes.
//! * Upstream publishes it at `data/expert-profile.bin` in https://github.com/Niko1221/Strata (MIT, `engine/strata/LICENSE`),
//!   byte-identical at the pin `41cf05a0` and at the older pin `d9ab8435` (`docs/upstream.md` lists it as left out of the import
//!   because `*.bin` is git-ignored). Commit-pinned raw URLs are immutable content; the SHA-256 is what is trusted, not the URL.
//!
//! * The 192 KiB file is small, so the exact upstream bytes are committed (`crates/deploy/data/expert-profile.bin`, the one
//!   `*.bin` exception in `.gitignore`; MIT notice in `crates/deploy/data/expert-profile.NOTICE`) and embedded in the
//!   binary with `include_bytes!`. First start therefore works offline.
//!
//! Policy: the expert tier is never silently lost. `leleka up` provisions the file (`--expert-profile-file`, else the bytes
//! embedded in the binary, else a download), checks the pinned digest, installs it atomically and fails closed; `--no-expert-tier` is the explicit opt-out. `status`,
//! `verify`, the ready summary and the supervisor log all say ON with the digest, or OFF with the reason.
use crate::{config::RunConfig, profile::Profile};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// SHA-256 of the upstream `data/expert-profile.bin` (the only table that has been quality-measured).
pub const PINNED_SHA256: &str = "8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf";
/// Its length: 24-byte header, 24,576 (layer, expert) u16 pairs, 48 x 512 i32 slot table.
pub const PINNED_BYTES: u64 = 196_632;
/// The upstream table, compiled into the binary (`crates/deploy/data/expert-profile.bin`; pinned by [`PINNED_SHA256`], which a
/// unit test checks, and checked again before every install).
pub static EMBEDDED: &[u8] = include_bytes!("../data/expert-profile.bin");

/// The embedded table when it is the one with digest `expected` (a profile that pins another digest gets `None`).
pub fn embedded_for(expected: &str) -> Option<&'static [u8]> {
    (sha256_hex(EMBEDDED) == expected).then_some(EMBEDDED)
}

/// Nothing larger is hashed or accepted (the pinned file is 192 KiB).
pub const MAX_BYTES: u64 = 1 << 20;
/// The Strata commit the sources below are pinned to (`docs/upstream.md`).
pub const UPSTREAM_COMMIT: &str = "41cf05a06a25dd29103b7b27a2279a3f60c21876";
/// Download sources, tried in order. All serve the same bytes; each result is checked against [`PINNED_SHA256`].
pub const SOURCES: [&str; 3] = [
    "https://raw.githubusercontent.com/Niko1221/Strata/41cf05a06a25dd29103b7b27a2279a3f60c21876/data/expert-profile.bin",
    "https://cdn.jsdelivr.net/gh/Niko1221/Strata@41cf05a06a25dd29103b7b27a2279a3f60c21876/data/expert-profile.bin",
    // The first import's pin; upstream rewrote its history afterwards, so this one may disappear.
    "https://raw.githubusercontent.com/Niko1221/Strata/d9ab8435f654c368c586340d490915f6addf56a3/data/expert-profile.bin",
];
/// The engine switches `up` sets when the tier is on.
pub const PROFILE_ENV: &str = "LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE";
pub const SLOTS_ENV: &str = "LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS";

/// `8f59b4aa...388975baf`, the form the docs use.
pub fn short_digest(digest: &str) -> String {
    if digest.len() > 20 {
        format!("{}...{}", &digest[..8], &digest[digest.len() - 9..])
    } else {
        digest.to_owned()
    }
}

/// The digest the profile requires: its own `expert_profile_sha256`, else the pinned upstream one.
pub fn expected_digest(profile: &Profile) -> &str {
    profile
        .expert_profile_sha256
        .as_deref()
        .unwrap_or(PINNED_SHA256)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// What is at `path`: nothing, a file with the expected digest, or something else (with the digest it has).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileState {
    Absent,
    Valid,
    WrongDigest { actual: String },
}

pub fn file_state(path: &Path, expected: &str) -> FileState {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else {
        return FileState::Absent;
    };
    let mut bytes = Vec::new();
    // One byte over the limit tells "too large" without reading a model-sized file into memory.
    if file.take(MAX_BYTES + 1).read_to_end(&mut bytes).is_err() {
        return FileState::Absent;
    }
    if bytes.len() as u64 > MAX_BYTES {
        return FileState::WrongDigest {
            actual: format!("(larger than {MAX_BYTES} bytes)"),
        };
    }
    let actual = sha256_hex(&bytes);
    if actual == expected {
        FileState::Valid
    } else {
        FileState::WrongDigest { actual }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// provisioning

/// What `provision` did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The file was already there with the expected digest; nothing was touched.
    AlreadyPresent,
    Installed {
        /// Where the bytes came from (a URL or a local path).
        origin: String,
        /// A different file that was in the way, moved (never deleted) to this name.
        moved_aside: Option<PathBuf>,
    },
}

pub struct Request<'a> {
    pub dest: &'a Path,
    pub expected: &'a str,
    /// `--expert-profile-file`: install this file instead of downloading (the offline route).
    pub local: Option<&'a Path>,
    /// The table compiled into the binary ([`embedded_for`]): installed before any download, so first start works offline.
    pub embedded: Option<&'a [u8]>,
    /// Download sources in order, the fallback after the embedded bytes (empty: no download is attempted).
    pub sources: &'a [&'a str],
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Verify the staged `part` file and move it into place atomically; a file that was in the way is renamed, not deleted.
fn commit(part: &Path, dest: &Path, expected: &str) -> Result<Option<PathBuf>, String> {
    match file_state(part, expected) {
        FileState::Valid => {}
        FileState::Absent => return Err(format!("{} was not written", part.display())),
        FileState::WrongDigest { actual } => {
            let _ = std::fs::remove_file(part);
            return Err(format!("sha256 {actual} is not the expected {expected}"));
        }
    }
    let mut moved = None;
    if dest.exists() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let aside = with_suffix(dest, &format!(".rejected-{stamp}"));
        std::fs::rename(dest, &aside)
            .map_err(|e| format!("cannot move {} aside: {e}", dest.display()))?;
        moved = Some(aside);
    }
    // Same directory, so the rename is atomic: the engine never sees a half-written table.
    std::fs::rename(part, dest).map_err(|e| format!("cannot install {}: {e}", dest.display()))?;
    Ok(moved)
}

/// `Outcome::Installed::origin` of the bytes compiled into the binary.
pub const EMBEDDED_ORIGIN: &str = "the table embedded in this leleka binary";

/// Put a file with the expected digest at `request.dest`, or fail with a message that says what to do.
///
/// Order: `local` (explicit), the `embedded` bytes, then the download sources.
///
/// `fetch(url, part)` downloads one URL to `part` (the caller picks the tool; tests pass a fake). A source that fails or
/// returns another digest is skipped; when none works the error names every failure and the two ways out
/// (`--expert-profile-file PATH`, `--no-expert-tier`). Nothing unverified is ever left at `dest`.
pub fn provision(
    request: &Request,
    fetch: &mut dyn FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Outcome, String> {
    if file_state(request.dest, request.expected) == FileState::Valid {
        return Ok(Outcome::AlreadyPresent);
    }
    if let Some(parent) = request.dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let part = with_suffix(request.dest, ".part");
    let _ = std::fs::remove_file(&part);
    if let Some(local) = request.local {
        let size = std::fs::metadata(local)
            .map_err(|e| format!("--expert-profile-file {}: {e}", local.display()))?
            .len();
        if size > MAX_BYTES {
            return Err(format!(
                "--expert-profile-file {} has {size} bytes; the expert profile is {PINNED_BYTES}",
                local.display()
            ));
        }
        std::fs::copy(local, &part).map_err(|e| format!("cannot copy {}: {e}", local.display()))?;
        let moved_aside = commit(&part, request.dest, request.expected)
            .map_err(|e| format!("--expert-profile-file {}: {e}; only the pinned upstream table is accepted (a table of your own needs a profile with its own expert_profile_sha256 and a quality gate)", local.display()))?;
        return Ok(Outcome::Installed {
            origin: local.display().to_string(),
            moved_aside,
        });
    }
    let mut failures = Vec::new();
    if let Some(bytes) = request.embedded {
        let result = std::fs::write(&part, bytes)
            .map_err(|e| format!("cannot write {}: {e}", part.display()))
            .and_then(|()| commit(&part, request.dest, request.expected));
        match result {
            Ok(moved_aside) => {
                return Ok(Outcome::Installed {
                    origin: EMBEDDED_ORIGIN.to_owned(),
                    moved_aside,
                });
            }
            Err(message) => {
                let _ = std::fs::remove_file(&part);
                failures.push(format!("{EMBEDDED_ORIGIN}: {message}"));
            }
        }
    }
    if request.sources.is_empty() {
        return Err(format!(
            "no download source is known for sha256 {}{}; copy the file to {} or pass --expert-profile-file PATH",
            request.expected,
            if failures.is_empty() {
                String::new()
            } else {
                format!(" ({})", failures.join("; "))
            },
            request.dest.display()
        ));
    }
    for url in request.sources {
        let result = fetch(url, &part).and_then(|()| commit(&part, request.dest, request.expected));
        match result {
            Ok(moved_aside) => {
                return Ok(Outcome::Installed {
                    origin: (*url).to_owned(),
                    moved_aside,
                });
            }
            Err(message) => {
                let _ = std::fs::remove_file(&part);
                failures.push(format!("{url}: {message}"));
            }
        }
    }
    Err(format!(
        "the expert profile (sha256 {}) could not be obtained:\n  {}\nnothing was installed. Offline or behind a proxy: download {} on another machine, copy it here and pass --expert-profile-file PATH; \
         to run without the ranked VRAM expert tier (slower), pass --no-expert-tier",
        short_digest(request.expected),
        failures.join("\n  "),
        request.sources[0]
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// the ON/OFF report

/// Whether the VRAM expert tier is in force for a configuration, and why not when it is not. Never silent: every
/// consumer (`status`, `verify`, the ready summary, the supervisor log) prints [`TierReport::line`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TierReport {
    pub on: bool,
    /// The deliberate opt-out (`--no-expert-tier`), as opposed to a missing or wrong file.
    pub opted_out: bool,
    pub path: Option<String>,
    /// SHA-256 of the file on disk (when there is one).
    pub sha256: Option<String>,
    pub expected_sha256: Option<String>,
    pub reason: String,
}

impl TierReport {
    /// One line for the operator; OFF lines start with a capitalised warning so they stand out in a log.
    pub fn line(&self) -> String {
        if self.on {
            format!(
                "expert tier ON  ({} sha256 {}{})",
                self.path.as_deref().unwrap_or("?"),
                self.sha256.as_deref().map_or("?".to_owned(), short_digest),
                if self.sha256.as_deref() == Some(PINNED_SHA256) {
                    ", the pinned upstream table"
                } else {
                    ", this profile's own digest"
                }
            )
        } else {
            format!(
                "WARNING expert tier OFF: {} (ranked VRAM expert slots are not used; decode is much slower)",
                self.reason
            )
        }
    }
}

impl FileState {
    /// From a digest observed elsewhere (the WSL bridge runs `sha256sum` in the distribution): `None` = no such file.
    pub fn from_digest(observed: Option<&str>, expected: &str) -> FileState {
        match observed {
            None => FileState::Absent,
            Some(actual) if actual == expected => FileState::Valid,
            Some(actual) => FileState::WrongDigest {
                actual: actual.to_owned(),
            },
        }
    }
}

/// The tier state of `config`, judged from the files on disk (a 192 KiB hash; no engine, no GPU).
pub fn tier_report(config: &RunConfig, assets: &Path) -> TierReport {
    let expected = expected_digest(&config.profile).to_owned();
    match &config.profile.expert_profile {
        Some(relative) => {
            let path = assets.join(relative);
            tier_report_with(config, &path.display().to_string(), || {
                file_state(&path, &expected)
            })
        }
        None => tier_report_with(config, "", || FileState::Absent),
    }
}

/// [`tier_report`] with the file's state supplied by the caller (`shown` is the path to print; `state` is only called when needed).
pub fn tier_report_with(
    config: &RunConfig,
    shown: &str,
    state: impl FnOnce() -> FileState,
) -> TierReport {
    let profile = &config.profile;
    let expected = expected_digest(profile).to_owned();
    let off = |reason: String, opted_out: bool, path: Option<String>, sha256: Option<String>| {
        TierReport {
            on: false,
            opted_out,
            path,
            sha256,
            expected_sha256: Some(expected.clone()),
            reason,
        }
    };
    if profile.expert_profile.is_none() {
        return TierReport {
            expected_sha256: None,
            ..off(
                format!("profile {} names no expert profile", profile.name),
                false,
                None,
                None,
            )
        };
    }
    let shown = shown.to_owned();
    if !config.expert_tier {
        return off(
            "--no-expert-tier was given to `leleka up` (explicit opt-out)".into(),
            true,
            Some(shown),
            None,
        );
    }
    match state() {
        FileState::Absent => off(
            format!(
                "{shown} is missing; run `leleka up` (it installs the pinned table) or pass --expert-profile-file PATH"
            ),
            false,
            Some(shown),
            None,
        ),
        FileState::WrongDigest { actual } => off(
            format!(
                "{shown} has sha256 {actual}, not the pinned {}; it is not used",
                short_digest(&expected)
            ),
            false,
            Some(shown),
            Some(actual),
        ),
        FileState::Valid => {
            if config.engine_env.contains_key(PROFILE_ENV) {
                TierReport {
                    on: true,
                    opted_out: false,
                    path: Some(shown),
                    sha256: Some(expected.clone()),
                    expected_sha256: Some(expected),
                    reason: String::new(),
                }
            } else {
                off(
                    "the file is valid but leleka.json was written without it; rerun `leleka up`"
                        .into(),
                    false,
                    Some(shown),
                    Some(expected.clone()),
                )
            }
        }
    }
}

/// The engine environment for a start, and the tier report it was built from: the configured environment minus the
/// expert-tier switches when the table is not valid. `up` only sets them for a verified file; this keeps the engine from
/// reading a file that went missing or changed since, and the report is what the supervisor logs.
pub fn start_environment(
    config: &RunConfig,
    assets: &Path,
) -> (BTreeMap<String, String>, TierReport) {
    let mut env = config.engine_environment();
    let report = tier_report(config, assets);
    if !report.on {
        env.remove(PROFILE_ENV);
        env.remove(SLOTS_ENV);
    }
    (env, report)
}

#[cfg(test)]
mod tests;
