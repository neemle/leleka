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

/// What is at `path`: nothing, a file with the expected digest, or something else (with the digest it has).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileState {
    Absent,
    Valid,
    WrongDigest { actual: String },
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

/// `Outcome::Installed::origin` of the bytes compiled into the binary.
pub const EMBEDDED_ORIGIN: &str = "the table embedded in this leleka binary";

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

#[cfg(test)]
mod tests;

mod embedded_for_fn;
#[allow(unused_imports)]
use embedded_for_fn::commit;
#[allow(unused_imports)]
pub use embedded_for_fn::embedded_for;
#[allow(unused_imports)]
pub use embedded_for_fn::expected_digest;
#[allow(unused_imports)]
pub use embedded_for_fn::file_state;
#[allow(unused_imports)]
pub use embedded_for_fn::provision;
#[allow(unused_imports)]
pub use embedded_for_fn::sha256_hex;
#[allow(unused_imports)]
pub use embedded_for_fn::short_digest;
#[allow(unused_imports)]
pub use embedded_for_fn::tier_report;
#[allow(unused_imports)]
use embedded_for_fn::with_suffix;
mod tier_report_with_fn;
#[allow(unused_imports)]
pub use tier_report_with_fn::start_environment;
#[allow(unused_imports)]
pub use tier_report_with_fn::tier_report_with;
