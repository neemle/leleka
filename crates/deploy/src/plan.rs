//! The deployment plan: what `up` would do, derived from what is already on the machine.
//!
//! `gather` reads the host (no writes, no hashing of model files, no network). `plan_steps` is pure over the
//! gathered state, so a fresh machine, a half-finished run and a finished deployment are all unit-tested.
//! `--dry-run` prints this plan; execution (`steps.rs`) walks the same list and runs only the `Todo` entries,
//! which is what makes a re-run idempotent and a crashed run resumable.
use crate::{
    cli::{ModeChoice, UpOptions},
    config::{KarArg, RunConfig},
    facts::{Facts, ProbeRequest, probe},
    layout::{BINARIES, MANIFEST, MTP_FILES, Paths, missing_asset_bytes},
    manifest::Manifest,
    preflight::{ExpertProfileState, Needs, Report, evaluate},
    profile::{ARCHIVE_BYTES, KarSource, Profile, resolve},
    units::UnitScope,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub const CUBLAS_VERSION: &str = "12.9.1.4";
pub const CUBLAS_URL: &str = concat!(
    "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/linux-x86_64/",
    "libcublas-linux-x86_64-12.9.1.4-archive.tar.xz"
);
pub const CUBLAS_SHA256: &str = "546addc4a9d82b8f23aa9ba9274b6bc0429a63008a31c759884ac24880796057";
pub const CUBLAS_BYTES: u64 = 933_611_504;
pub const EXPERT_PROFILE_SHA256: &str = crate::expert_profile::PINNED_SHA256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Systemd(UnitScopeTag),
    Foreground,
    /// Prepare everything, start nothing.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum UnitScopeTag {
    System,
    User,
}

#[derive(Debug)]
pub struct Context {
    pub opts: UpOptions,
    pub facts: Facts,
    pub paths: Paths,
    pub bin_src: PathBuf,
    pub manifest: Option<Result<Manifest, String>>,
    pub profile: Result<Profile, String>,
    pub mode: Mode,
    pub service_user: String,
    pub config: Option<RunConfig>,
    pub report: Option<Report>,
    pub needs: Needs,
}

/// What exists on disk now, reduced to the facts the plan needs.
#[derive(Clone, Debug, Default)]
pub struct FsState {
    pub dirs_exist: bool,
    pub binaries_current: bool,
    pub binaries_source_ok: bool,
    pub cublas_ready: bool,
    pub secrets_present: bool,
    pub shards_stamp_ok: bool,
    pub kar_stamp_ok: bool,
    /// The archive file has the pinned length and its provenance sidecar exists.
    pub kar_present: bool,
    pub mtp_present: bool,
    pub tokenizer_present: bool,
    pub configs_current: bool,
    pub unit_current: bool,
    pub service_ready: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", content = "why", rename_all = "lowercase")]
pub enum StepState {
    Done(String),
    Todo(String),
    Skip(String),
    Blocked(String),
}

#[derive(Clone, Debug, Serialize)]
pub struct Step {
    pub id: &'static str,
    pub title: String,
    #[serde(flatten)]
    pub state: StepState,
    pub commands: Vec<String>,
}

#[cfg(test)]
mod tests;

mod expert_table_step;
mod gather_state;
mod host_steps;
mod model_steps;
mod render;
mod scope;
mod service_steps;
mod step_plan;
mod step_state;

pub use gather_state::{expert_profile_state, gather, service_running, sha256_hex};
pub use render::render_plan;
pub use scope::resolve_mode;
pub use step_plan::plan_steps;

use expert_table_step::expert_profile_step;
use host_steps::{
    binaries_step, cublas_step, layout_step, preflight_step, secrets_step, strata_next,
};
use model_steps::{
    config_step, kar_state, kar_step, model_step, mtp_pack_step, tokenizer_step, trusts_archive,
};
use service_steps::{ready_step, service_steps};
use step_plan::{gib_text, windows_shards_present};
use step_state::step;
