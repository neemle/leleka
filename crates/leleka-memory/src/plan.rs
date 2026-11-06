//! The startup budget: one pure function from what the host has and what the runtime will allocate to either a plan
//! (cache budgets sized from what is left) or a refusal with the numbers and what to change.
//!
//! ```text
//! available (MemAvailable, cgroup headroom)          A
//!   - sealed KAR memfd still to be created           (0 when inherited: already resident)
//!   - fixed host items still to be allocated         F   expert bank, pinned K/V image, staging rings, pool scratch
//!   = after the fixed footprint                      R = A - F
//! refuse when R < soft_floor + reserve
//! elastic = R - soft_floor - reserve                 what the caches may grow into
//!   resident complement (explicit)  <= elastic
//!   prefix cache (auto: share% of the rest, capped)  or conversation checkpoints (when no prefix cache)
//! ```
//! The two floors then drive the runtime monitor ([`crate::pressure`]): below `soft_floor` the caches shed, below
//! `hard_floor` new requests are refused.

use crate::host::{HostFacts, wsl_advice};
use crate::inventory::Space;
use serde::Serialize;

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// Thresholds and shares. `for_host` derives them from the machine; every field is an operator override point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Policy {
    /// Below this much available memory the caches shed.
    pub soft_floor: u64,
    /// Below this new requests are refused with 503 `memory_pressure`.
    pub hard_floor: u64,
    /// Slack kept on top of `soft_floor` after the fixed footprint for the transients of one request (a conversation
    /// checkpoint is ~118 MB, a prefix node state ~127 MB, import staging) and for lazy growth the plan does not model.
    /// It is also the margin above the soft floor at which the caches stop admitting (see `Policy::admit_floor`).
    pub reserve: u64,
    /// Leaving a level needs this much margin above its threshold.
    pub hysteresis: u64,
    /// Share of the elastic memory an `auto` prefix cache takes, percent.
    pub cache_share_percent: u64,
    /// Ceiling of an `auto` prefix cache.
    pub prefix_cap: u64,
    /// An `auto` cache smaller than this is off.
    pub min_useful_cache: u64,
    /// PSI is system wide and is raised by any reader streaming a file through the page cache (job 910: a `dd` of the
    /// KAR file drove `full` to 5.2% with 68 GiB available), so it only counts while available memory is below this;
    /// above it the stalls are not about us.
    pub psi_guard_available: u64,
    /// PSI `some avg10` (percent of time stalled) that starts shedding.
    pub psi_some_shed: f64,
    /// PSI `full avg10` that starts refusing requests.
    pub psi_full_reject: f64,
    /// Swap-out rate (pages/s, system wide) that starts shedding.
    pub swapout_pages_per_s_shed: u64,
    /// VRAM kept free for what the context does not account (cuBLAS workspaces, graphs, driver).
    pub vram_headroom: u64,
    /// Refuse to start when the fixed footprint does not fit (false: log it and go on).
    pub enforce: bool,
}

/// What the operator asked of a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheWish {
    Off,
    Auto,
    Bytes(u64),
}

/// How the sealed KAR archive is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KarForm {
    /// Inherited sealed memfd, already resident (already out of `MemAvailable`).
    MemfdInherited { bytes: u64 },
    /// This process creates the memfd: its bytes are still to be taken from `MemAvailable`.
    MemfdToCreate { bytes: u64 },
    /// A read-only file (laptop profile): the OS file cache holds what is read.
    File { bytes: u64 },
}

/// A host allocation the runtime has yet to make.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FixedItem {
    pub name: String,
    pub bytes: u64,
    pub space: Space,
    pub formula: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VramFacts {
    pub free: u64,
    pub total: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanInput {
    pub host: HostFacts,
    pub policy: Policy,
    pub kar: KarForm,
    pub fixed: Vec<FixedItem>,
    pub prefix: CacheWish,
    /// Conversation checkpoints (`--prompt-cache N`), used only when there is no prefix cache.
    pub conversation_checkpoints: u64,
    pub checkpoint_bytes: u64,
    /// `--resident-budget-gib` in bytes (pinned complement of the expert bank), if asked.
    pub resident_complement: Option<u64>,
    pub vram: Option<VramFacts>,
    /// The context's declared device budget (`--gpu-budget`).
    pub vram_budget: u64,
    /// A measured lower bound of the device footprint; `None` = only warn.
    pub vram_fixed_estimate: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VramPlan {
    pub free: u64,
    pub total: u64,
    pub budget: u64,
    pub headroom: u64,
}

/// A granted budget.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Plan {
    pub available_before: Option<u64>,
    pub kar_to_create: u64,
    pub fixed_bytes: u64,
    pub fixed: Vec<FixedItem>,
    pub available_after_fixed: Option<u64>,
    pub elastic: u64,
    pub resident_complement_bytes: u64,
    pub prefix_bytes: u64,
    pub conversation_checkpoints: u64,
    pub conversation_bytes: u64,
    pub soft_floor: u64,
    pub hard_floor: u64,
    pub policy: Policy,
    /// Telemetry was missing: caches are off, the monitor sheds.
    pub blind: bool,
    pub vram: Option<VramPlan>,
    /// Everything the plan changed from what was asked, and every warning.
    pub notes: Vec<String>,
}

/// A refusal to start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Refusal {
    pub code: &'static str,
    pub message: String,
    pub numbers: Vec<(String, u64)>,
    pub advice: Vec<String>,
}

#[cfg(test)]
mod tests;

mod impl_policy;
#[allow(unused_imports)]
pub use impl_policy::*;
mod auto_prefix_budget;
#[allow(unused_imports)]
pub use auto_prefix_budget::*;
