//! The memory governor: one object that owns the budget plan, watches the host, decides the pressure level, answers
//! "may this request start?" and tells the cache owners how much to shed, and publishes everything as one JSON report.
//!
//! Threads: the engine's owner thread calls [`Governor::admit`], [`Governor::directive`] and the `note_*` methods
//! (cheap, lock-light); one sampler thread ([`Governor::spawn_sampler`]) reads the host every `sample_interval`,
//! updates the level and publishes the report; status queries read the published text from
//! [`Governor::published_report`].

use crate::census::Census;
use crate::host::{HostFacts, ProcSource};
use crate::inventory::Inventory;
use crate::ledger::Ledger;
use crate::lock::{LockDecision, LockMode, LockOutcome};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use crate::lock::{plan_lock, residency_from_smaps};
use crate::plan::{GIB, MIB, Plan, Policy, Refusal, gib};
use crate::pressure::{Level, Monitor, Sample, Transition};
use crate::pressure_port::{MemoryPressure, ProcPressure};
use leleka_obs::time::{AnyClock, Clock};
use serde::Serialize;
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const NONE: u64 = u64::MAX;
/// Windows: at most one working-set trim per this long while the host reads below the soft floor.
const WORKING_SET_TRIM_EVERY: Duration = Duration::from_millis(250);

/// Operator-visible settings; every one has an environment override (`LELEKA_MEMORY_*`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GovernorConfig {
    pub policy: Policy,
    pub sample_interval_ms: u64,
    pub lock_mode: LockMode,
    /// Pull swapped memfd pages back in (`MADV_POPULATE_READ`) when the host has the memory.
    pub heal: bool,
    /// Bytes a heal tick may populate.
    pub heal_bytes_per_tick: u64,
    /// How often the memfd residency is read from smaps.
    pub residency_every_ms: u64,
    pub log: bool,
}

/// What a request needs from the governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestShape {
    pub prompt_tokens: u64,
    pub max_new_tokens: u64,
    /// The engine's context (cells of the pinned K/V image).
    pub max_context: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Refuse {
    /// HTTP status the control plane answers with.
    pub status: u16,
    /// Machine-readable error code: `memory_pressure` or `context_length_exceeded`.
    pub code: &'static str,
    pub message: String,
    pub retry_after_secs: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Admission {
    Admit,
    Refuse(Refuse),
}

/// What the cache owners must do now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ShedDirective {
    pub level: Level,
    /// `Some(bytes)`: the prefix cache budget to enforce now (evict down to it); `None`: its configured budget.
    pub prefix_budget: Option<u64>,
    /// Drop the conversation checkpoints (keep the root).
    pub drop_conversation: bool,
}

/// Transitions kept for the report.
#[derive(Clone, Debug, Serialize)]
pub struct TransitionRecord {
    pub at_ms: u64,
    pub from: Level,
    pub to: Level,
    pub reason: String,
}

#[derive(Default)]
struct Counters {
    admitted: AtomicU64,
    rejected_pressure: AtomicU64,
    rejected_context: AtomicU64,
    shed_steps: AtomicU64,
    evicted_bytes: AtomicU64,
    samples: AtomicU64,
    heal_bytes: AtomicU64,
    heal_runs: AtomicU64,
    level_changes: AtomicU64,
}

/// What a lock attempt on the KAR memfd did, for the report.
#[derive(Clone, Debug, Serialize)]
pub struct LockReport {
    pub mode: LockMode,
    pub decision: LockDecision,
    pub outcome: LockOutcome,
    pub mapping_bytes: u64,
    /// A sparse archive (a memfd that holds only the extents the serve path reads): the bytes of those extents, which
    /// is what is locked, healed and counted; `None` for a full archive, where it is `mapping_bytes`.
    pub extent_bytes: Option<u64>,
    pub memlock_soft: Option<u64>,
    pub memlock_hard: Option<u64>,
    pub millis: f64,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct Guarded {
    mapping: crate::lock::FdMapping,
    report: LockReport,
    /// The extents of a sparse archive; `None` = the whole mapping is data. The heal cursor then walks their
    /// concatenation.
    extents: Option<Vec<crate::lock::Span>>,
    cursor: u64,
    last_swapped: u64,
    warned_swapped: u64,
    last_check: Option<Instant>,
    last: Option<crate::lock::Residency>,
}

/// Windows: when the working set was last trimmed (`NONE` = never), when that was last logged, and how many trims
/// happened.
struct TrimStats {
    last_ms: AtomicU64,
    last_log_ms: AtomicU64,
    count: AtomicU64,
}

impl TrimStats {
    fn new() -> Self {
        Self { last_ms: AtomicU64::new(NONE), last_log_ms: AtomicU64::new(0), count: AtomicU64::new(0) }
    }
}

/// What the governor keeps to tell about itself: the census of live mappings and pinned regions (filled by the
/// loaders and the stack's owners) and the last report [`Governor::publish`] rendered (JSON text, for the status
/// surface).
#[derive(Default)]
struct Reports {
    inventory: Inventory,
    published: Mutex<Option<String>>,
}

struct Inner {
    cfg: GovernorConfig,
    src: Arc<dyn MemoryPressure>,
    clock: AnyClock,
    epoch: Instant,
    plan: Mutex<Option<Plan>>,
    monitor: Mutex<Monitor>,
    policy: Mutex<Policy>,
    level: AtomicU8,
    reason: Mutex<String>,
    available: AtomicU64,
    sampled_at_ms: AtomicU64,
    prefix_planned: AtomicU64,
    prefix_target: AtomicU64,
    prefix_used: AtomicU64,
    last_shed_ms: AtomicU64,
    trim: TrimStats,
    since_ms: AtomicU64,
    transitions: Mutex<VecDeque<TransitionRecord>>,
    counters: Counters,
    ledger: Ledger,
    reports: Reports,
    vram: Mutex<Option<crate::plan::VramPlan>>,
    /// (predicted available after the fixed footprint, available measured after the stack opened)
    post_load: Mutex<Option<(u64, u64)>>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    guarded: Mutex<Option<Guarded>>,
    stop: AtomicBool,
}

/// The governor handle (cheap to clone).
#[derive(Clone)]
pub struct Governor {
    inner: Arc<Inner>,
    /// The page-locking adapter of the archive guard; `None` where the composition root installed none.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pages: Option<crate::lock::SharedPageLocking>,
}

/// Stops the sampler thread when dropped.
pub struct SamplerGuard {
    inner: Arc<Inner>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(test)]
mod pressure_tests;
#[cfg(test)]
mod tests;

mod governor_config;
pub use governor_config::*;
mod operations;
mod sampler_guard;
