//! The memory governor: one object that owns the budget plan, watches the host, decides the pressure level, answers
//! "may this request start?" and tells the cache owners how much to shed, and publishes everything as one JSON report.
//!
//! Threads: the engine's owner thread calls [`Governor::admit`], [`Governor::directive`] and the `note_*` methods
//! (cheap, lock-light); one sampler thread ([`Governor::spawn_sampler`]) reads the host every `sample_interval`,
//! updates the level and publishes the report; status queries read the published text from [`published_report`].

use crate::census::Census;
use crate::host::{HostFacts, ProcSource, RealProc};
use crate::inventory::Inventory;
use crate::ledger::Ledger;
use crate::lock::{LockDecision, LockMode, LockOutcome};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use crate::lock::{plan_lock, residency_from_smaps};
use crate::plan::{GIB, MIB, Plan, Policy, Refusal, gib};
use crate::pressure::{Level, Monitor, Sample, Transition};
use serde::Serialize;
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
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

impl GovernorConfig {
    pub fn new(policy: Policy) -> Self {
        Self { policy, sample_interval_ms: 1000, lock_mode: LockMode::Try, heal: true, heal_bytes_per_tick: GIB, residency_every_ms: 30_000, log: true }
    }

    /// Defaults for the host, then the `LELEKA_MEMORY_*` overrides. An unparsable override is an error naming the variable
    /// (a typo must not silently keep the default of a safety setting).
    pub fn from_env(mem_total: u64, laptop: bool, env: &dyn Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mut cfg = Self::new(Policy::for_host(mem_total, laptop));
        let number = |name: &str| -> Result<Option<u64>, String> {
            match env(name) {
                None => Ok(None),
                Some(v) => v.trim().parse::<u64>().map(Some).map_err(|_| format!("{name}={v:?} is not a number")),
            }
        };
        if let Some(v) = number("LELEKA_MEMORY_SOFT_FLOOR_MIB")? {
            cfg.policy.soft_floor = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_HARD_FLOOR_MIB")? {
            cfg.policy.hard_floor = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_RESERVE_MIB")? {
            cfg.policy.reserve = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_HYSTERESIS_MIB")? {
            cfg.policy.hysteresis = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_CACHE_SHARE_PERCENT")? {
            if v == 0 || v > 100 {
                return Err(format!("LELEKA_MEMORY_CACHE_SHARE_PERCENT={v} must be 1..=100"));
            }
            cfg.policy.cache_share_percent = v;
        }
        if let Some(v) = number("LELEKA_MEMORY_SWAPOUT_PAGES_PER_S")? {
            cfg.policy.swapout_pages_per_s_shed = v;
        }
        let float = |name: &str| -> Result<Option<f64>, String> {
            match env(name) {
                None => Ok(None),
                Some(v) => v.trim().parse::<f64>().ok().filter(|f| f.is_finite() && *f >= 0.0).map(Some).ok_or_else(|| format!("{name}={v:?} is not a non-negative number")),
            }
        };
        if let Some(v) = number("LELEKA_MEMORY_PSI_GUARD_MIB")? {
            cfg.policy.psi_guard_available = v.saturating_mul(MIB);
        }
        if let Some(v) = float("LELEKA_MEMORY_PSI_SOME_SHED")? {
            cfg.policy.psi_some_shed = v;
        }
        if let Some(v) = float("LELEKA_MEMORY_PSI_FULL_REJECT")? {
            cfg.policy.psi_full_reject = v;
        }
        if let Some(v) = number("LELEKA_MEMORY_ENFORCE")? {
            cfg.policy.enforce = v != 0;
        }
        if let Some(v) = number("LELEKA_MEMORY_SAMPLE_MS")? {
            cfg.sample_interval_ms = v.clamp(50, 60_000);
        }
        if let Some(v) = number("LELEKA_MEMORY_HEAL")? {
            cfg.heal = v != 0;
        }
        if let Some(v) = number("LELEKA_MEMORY_RESIDENCY_S")? {
            cfg.residency_every_ms = v.saturating_mul(1000).max(1000);
        }
        if let Some(v) = env("LELEKA_MEMORY_LOCK") {
            cfg.lock_mode = LockMode::parse(v.trim()).ok_or_else(|| format!("LELEKA_MEMORY_LOCK={v:?} must be off, try or require"))?;
        }
        if cfg.policy.hard_floor >= cfg.policy.soft_floor {
            return Err(format!(
                "hard floor {} MiB must be below the soft floor {} MiB (LELEKA_MEMORY_HARD_FLOOR_MIB / SOFT_FLOOR_MIB)",
                cfg.policy.hard_floor >> 20,
                cfg.policy.soft_floor >> 20
            ));
        }
        Ok(cfg)
    }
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
    /// A sparse archive (a memfd that holds only the extents the serve path reads): the bytes of those extents, which is what is
    /// locked, healed and counted; `None` for a full archive, where it is `mapping_bytes`.
    pub extent_bytes: Option<u64>,
    pub memlock_soft: Option<u64>,
    pub memlock_hard: Option<u64>,
    pub millis: f64,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct Guarded {
    mapping: crate::lock::FdMapping,
    report: LockReport,
    /// The extents of a sparse archive; `None` = the whole mapping is data. The heal cursor then walks their concatenation.
    extents: Option<Vec<crate::lock::Span>>,
    cursor: u64,
    last_swapped: u64,
    warned_swapped: u64,
    last_check: Option<Instant>,
    last: Option<crate::lock::Residency>,
}

struct Inner {
    cfg: GovernorConfig,
    src: Arc<dyn ProcSource + Send + Sync>,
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
    /// Windows: when the working set was last trimmed (`NONE` = never), when that was last logged, and how many trims happened.
    last_trim_ms: AtomicU64,
    last_trim_log_ms: AtomicU64,
    trims: AtomicU64,
    since_ms: AtomicU64,
    transitions: Mutex<VecDeque<TransitionRecord>>,
    counters: Counters,
    ledger: Ledger,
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
}

static GLOBAL: OnceLock<Governor> = OnceLock::new();
static PUBLISHED: Mutex<Option<String>> = Mutex::new(None);

/// The last report the sampler published (JSON text), for the status surface.
pub fn published_report() -> Option<String> {
    PUBLISHED.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Governor {
    pub fn new(cfg: GovernorConfig, src: Arc<dyn ProcSource + Send + Sync>) -> Self {
        let policy0 = cfg.policy;
        let monitor = Monitor::new(policy0);
        Self {
            inner: Arc::new(Inner {
                cfg,
                src,
                epoch: Instant::now(),
                plan: Mutex::new(None),
                monitor: Mutex::new(monitor),
                policy: Mutex::new(policy0),
                level: AtomicU8::new(Level::Normal as u8),
                reason: Mutex::new("startup".into()),
                available: AtomicU64::new(NONE),
                sampled_at_ms: AtomicU64::new(0),
                prefix_planned: AtomicU64::new(0),
                prefix_target: AtomicU64::new(NONE),
                prefix_used: AtomicU64::new(0),
                last_shed_ms: AtomicU64::new(0),
                last_trim_ms: AtomicU64::new(NONE),
                last_trim_log_ms: AtomicU64::new(0),
                trims: AtomicU64::new(0),
                since_ms: AtomicU64::new(0),
                transitions: Mutex::new(VecDeque::new()),
                counters: Counters::default(),
                ledger: Ledger::new(),
                vram: Mutex::new(None),
                post_load: Mutex::new(None),
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                guarded: Mutex::new(None),
                stop: AtomicBool::new(false),
            }),
        }
    }

    /// A governor over the real `/proc`.
    pub fn real(cfg: GovernorConfig) -> Self {
        Self::new(cfg, Arc::new(RealProc))
    }

    /// Make this the process-wide governor (the first install wins; later ones are returned unchanged).
    pub fn install(self) -> &'static Governor {
        GLOBAL.get_or_init(|| self)
    }
    pub fn global() -> Option<&'static Governor> {
        GLOBAL.get()
    }

    /// Replace the pressure floors at run time (diagnostics and the shed tests: move the thresholds next to the memory
    /// the host has now, so the whole shed path runs without ever approaching the real limit). `hard < soft` is required.
    pub fn set_floors(&self, soft_floor: u64, hard_floor: u64) -> Result<(), String> {
        if hard_floor >= soft_floor {
            return Err(format!("hard floor {hard_floor} must be below the soft floor {soft_floor}"));
        }
        let mut policy = lock(&self.inner.policy);
        policy.soft_floor = soft_floor;
        policy.hard_floor = hard_floor;
        lock(&self.inner.monitor).set_policy(*policy);
        drop(policy);
        self.log(&format!("floors set to soft {} MiB / hard {} MiB", soft_floor >> 20, hard_floor >> 20));
        Ok(())
    }

    pub fn config(&self) -> &GovernorConfig {
        &self.inner.cfg
    }
    pub fn policy(&self) -> Policy {
        *lock(&self.inner.policy)
    }
    pub fn inventory(&self) -> &'static Inventory {
        Inventory::global()
    }
    pub fn ledger(&self) -> &Ledger {
        &self.inner.ledger
    }
    pub fn source(&self) -> &(dyn ProcSource + Send + Sync) {
        &*self.inner.src
    }
    pub fn probe(&self) -> HostFacts {
        HostFacts::probe(&*self.inner.src)
    }
    pub fn census(&self) -> Census {
        Census::take(&*self.inner.src)
    }
    fn now_ms(&self) -> u64 {
        self.inner.epoch.elapsed().as_millis() as u64
    }
    pub fn log(&self, text: &str) {
        if self.inner.cfg.log {
            // Structured and rate limited like every other line; the lab scripts' bare form under LELEKA_LOG_LEGACY=1.
            if leleka_obs::settings().legacy {
                leleka_obs::legacy_line(&format!("leleka-memory: {text}"));
            } else {
                leleka_obs::emit_msg(leleka_obs::Level::Info, "memory", "leleka-memory:governor", text);
            }
        }
    }

    // ---- plan -------------------------------------------------------------------------------------------------

    /// Plan the budget (or refuse), log the plan, register the expected size of every fixed item in the inventory and keep
    /// the plan for the report.
    pub fn startup(&self, input: &crate::plan::PlanInput) -> Result<Plan, Refusal> {
        let plan = match crate::plan::plan(input) {
            Ok(plan) => plan,
            Err(refusal) => {
                self.log(&format!("REFUSING TO START: {refusal}"));
                return Err(refusal);
            }
        };
        let inv = self.inventory();
        for item in &plan.fixed {
            inv.set(
                crate::inventory::Entry::new("planned", &item.name, item.space, crate::inventory::When::Startup, &item.formula)
                    .expected(item.bytes)
                    .swappable(false),
            );
        }
        self.log(&format!(
            "budget: available {} - fixed {} - memfd to create {} = {} after the fixed footprint; floors soft {} / hard {}; elastic {}: resident complement {}, prefix cache {}, conversation checkpoints {} ({}){}",
            plan.available_before.map_or("unknown".into(), gib),
            gib(plan.fixed_bytes),
            gib(plan.kar_to_create),
            plan.available_after_fixed.map_or("unknown".into(), gib),
            gib(plan.soft_floor),
            gib(plan.hard_floor),
            gib(plan.elastic),
            gib(plan.resident_complement_bytes),
            gib(plan.prefix_bytes),
            plan.conversation_checkpoints,
            gib(plan.conversation_bytes),
            if plan.blind { "; BLIND: no memory telemetry, caches off" } else { "" }
        ));
        for note in &plan.notes {
            self.log(&format!("note: {note}"));
        }
        self.set_plan(plan.clone());
        Ok(plan)
    }

    /// The device check once the device is visible (`cuMemGetInfo`): refuse or note, and keep the numbers for the report.
    pub fn check_vram(&self, vram: crate::plan::VramFacts, budget: u64, fixed_estimate: Option<u64>) -> Result<(), Refusal> {
        match crate::plan::check_vram(&self.policy(), vram, budget, fixed_estimate) {
            Ok((plan, note)) => {
                if let Some(note) = note {
                    self.log(&format!("note: {note}"));
                }
                *lock(&self.inner.vram) = Some(plan);
                Ok(())
            }
            Err(refusal) => {
                self.log(&format!("REFUSING TO START: {refusal}"));
                Err(refusal)
            }
        }
    }

    /// Compare the plan's prediction with what the host really has after the stack opened, log the error when it matters and keep it for the
    /// report (`plan_check`). Returns `actual - predicted` in bytes (negative: the footprint was bigger than planned).
    pub fn note_post_load(&self, actual_available: Option<u64>) -> Option<i64> {
        let predicted = lock(&self.inner.plan).as_ref().and_then(|p| p.available_after_fixed)?;
        let actual = actual_available?;
        *lock(&self.inner.post_load) = Some((predicted, actual));
        let error = i128::from(actual) - i128::from(predicted);
        let error = i64::try_from(error).unwrap_or(if error < 0 { i64::MIN } else { i64::MAX });
        if error.unsigned_abs() > 512 * MIB {
            self.log(&format!(
                "WARNING: the startup plan predicted {} available after the fixed footprint, the host has {} after the stack opened ({:+} MiB): the footprint constants are off, caches are sized from the measured value",
                gib(predicted),
                gib(actual),
                error >> 20
            ));
        }
        Some(error)
    }

    pub fn set_plan(&self, plan: Plan) {
        self.inner.prefix_planned.store(plan.prefix_bytes, Ordering::Release);
        *lock(&self.inner.plan) = Some(plan);
    }
    pub fn plan(&self) -> Option<Plan> {
        lock(&self.inner.plan).clone()
    }
    /// The prefix budget decided at stack open (after the fixed items are resident); the shed target is relative to it.
    pub fn set_prefix_budget(&self, bytes: u64) {
        self.inner.prefix_planned.store(bytes, Ordering::Release);
    }

    // ---- level ------------------------------------------------------------------------------------------------

    pub fn level(&self) -> Level {
        Level::from_u8(self.inner.level.load(Ordering::Acquire))
    }

    /// The caller's own sample when the sampler thread has not delivered one for five intervals (it died, or was never started):
    /// a stuck `reject` must not outlive the thread that would have lifted it, so the owner thread drives the monitor itself.
    fn ensure_fresh(&self) {
        let interval = self.inner.cfg.sample_interval_ms.max(50);
        let now = self.now_ms();
        let last = self.inner.sampled_at_ms.load(Ordering::Acquire);
        if now.saturating_sub(last) > interval.saturating_mul(5) && self.inner.counters.samples.load(Ordering::Relaxed) > 0 {
            self.sample_at(now);
        }
    }
    /// A fresh reading of the effective available memory (one probe of a dozen small files).
    pub fn available_now(&self) -> Option<u64> {
        self.probe().effective_available()
    }
    /// The last sampled value (at most one sample interval old); `None` before the first sample or when unknown.
    pub fn available_cached(&self) -> Option<u64> {
        match self.inner.available.load(Ordering::Acquire) {
            NONE => None,
            v => Some(v),
        }
    }

    /// Take a sample now and apply it. Returns the transition, if any.
    pub fn sample_now(&self) -> Option<Transition> {
        self.sample_at(self.now_ms())
    }

    pub fn sample_at(&self, at_ms: u64) -> Option<Transition> {
        let facts = self.relieve_working_set(self.probe());
        let sample = Sample {
            at_ms,
            available: facts.effective_available(),
            psi: facts.psi,
            events: facts.cgroup.as_ref().and_then(|c| c.events),
            pswpout: facts.pswpout,
        };
        self.inner.counters.samples.fetch_add(1, Ordering::Relaxed);
        self.inner.available.store(sample.available.unwrap_or(NONE), Ordering::Release);
        self.inner.sampled_at_ms.store(at_ms, Ordering::Release);
        let transition = lock(&self.inner.monitor).update(&sample);
        if let Some(t) = &transition {
            self.inner.level.store(t.to as u8, Ordering::Release);
            self.inner.since_ms.store(at_ms, Ordering::Release);
            *lock(&self.inner.reason) = t.reason.0.clone();
            self.inner.counters.level_changes.fetch_add(1, Ordering::Relaxed);
            let mut q = lock(&self.inner.transitions);
            if q.len() >= 32 {
                q.pop_front();
            }
            q.push_back(TransitionRecord { at_ms, from: t.from, to: t.to, reason: t.reason.0.clone() });
            drop(q);
            self.log(&format!("memory pressure {} -> {}: {}", t.from.as_str(), t.to.as_str(), t.reason.0));
        }
        transition
    }

    // ---- admission and shedding -------------------------------------------------------------------------------

    /// May this request start? Context first (a request that can never fit is a 400, not a retry), then the pressure level,
    /// then whether its own transient memory would take the host below the hard floor.
    pub fn admit(&self, shape: &RequestShape) -> Admission {
        let c = &self.inner.counters;
        let needed = shape.prompt_tokens.saturating_add(shape.max_new_tokens).saturating_add(8);
        if needed > shape.max_context {
            c.rejected_context.fetch_add(1, Ordering::Relaxed);
            return Admission::Refuse(Refuse {
                status: 400,
                code: "context_length_exceeded",
                message: format!(
                    "the request needs {needed} tokens (prompt {} + up to {} new + 8) but the pinned K/V image holds {} tokens",
                    shape.prompt_tokens, shape.max_new_tokens, shape.max_context
                ),
                retry_after_secs: 0,
            });
        }
        self.ensure_fresh();
        let level = self.level();
        let retry = lock(&self.inner.monitor).retry_after_secs().max(1);
        if level == Level::Reject {
            c.rejected_pressure.fetch_add(1, Ordering::Relaxed);
            return Admission::Refuse(Refuse {
                status: 503,
                code: "memory_pressure",
                message: format!("host memory is under pressure ({}); retry shortly", lock(&self.inner.reason)),
                retry_after_secs: retry,
            });
        }
        // the transient of one request (checkpoint / node state / import staging) must not take the host below the hard floor
        let transient = self.policy().reserve / 4;
        if let Some(available) = self.available_now()
            && available.saturating_sub(transient) < self.policy().hard_floor {
                c.rejected_pressure.fetch_add(1, Ordering::Relaxed);
                return Admission::Refuse(Refuse {
                    status: 503,
                    code: "memory_pressure",
                    message: format!(
                        "{} available is within {} of the hard floor {}; retry shortly",
                        gib(available),
                        gib(transient),
                        gib(self.policy().hard_floor)
                    ),
                    retry_after_secs: retry,
                });
            }
        c.admitted.fetch_add(1, Ordering::Relaxed);
        Admission::Admit
    }

    /// Windows keeps touched mapped pages in the working set, where they count as used. When the host reads below the soft floor, hand them back to
    /// the standby list (at most every 250 ms) and read the host again, so that a dip caused only by trimmable mapped pages never reaches the monitor:
    /// a shed evicts prefix-cache blocks, and live runs showed it firing every few seconds at the floor (laptop 256k session, 2026-10-26: 113 blocks
    /// evicted, the fourth turn re-read 223k tokens in 32 minutes).
    fn relieve_working_set(&self, facts: HostFacts) -> HostFacts {
        self.relieve_working_set_below(facts, self.policy().soft_floor)
    }

    /// The available memory after handing the engine's trimmable working-set pages back, for a cache owner that needs `needed` bytes of it
    /// (a prefix-cache checkpoint must leave the admit floor free: a reading of 8.9 GiB against a floor of 9.2 GiB refused a 0.2 GiB checkpoint
    /// that the very next trim would have admitted, because the periodic trim only runs below the soft floor). At most one trim per 250 ms.
    pub fn available_after_relief(&self, needed: u64) -> Option<u64> {
        let facts = self.probe();
        self.relieve_working_set_below(facts, needed).effective_available()
    }

    fn relieve_working_set_below(&self, facts: HostFacts, threshold: u64) -> HostFacts {
        if !cfg!(windows) {
            return facts;
        }
        // A/B inside one engine (bring-up): no trim while the file named by LELEKA_NO_TRIM_FILE exists
        static NO_TRIM_FILE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        if NO_TRIM_FILE.get_or_init(|| std::env::var_os("LELEKA_NO_TRIM_FILE").map(std::path::PathBuf::from)).as_ref().is_some_and(|f| f.exists()) {
            return facts;
        }
        let Some(available) = facts.effective_available() else { return facts };
        if available >= threshold {
            return facts;
        }
        let now = self.now_ms();
        let last = self.inner.last_trim_ms.load(Ordering::Acquire);
        if last != NONE && now.saturating_sub(last) < WORKING_SET_TRIM_EVERY.as_millis() as u64 {
            return facts;
        }
        self.inner.last_trim_ms.store(now, Ordering::Release);
        if !crate::winproc::trim_working_set() {
            return facts;
        }
        let after = self.probe();
        let trims = self.inner.trims.fetch_add(1, Ordering::Relaxed) + 1;
        if trims == 1 || now.saturating_sub(self.inner.last_trim_log_ms.load(Ordering::Relaxed)) >= 10_000 {
            self.inner.last_trim_log_ms.store(now, Ordering::Relaxed);
            self.log(&format!(
                "working set trimmed (#{trims}): available {} -> {} MiB",
                available >> 20,
                after.effective_available().unwrap_or(0) >> 20
            ));
        }
        after
    }

    /// What the cache owners must do at this level. The prefix target steps down by a quarter per second while shedding.
    pub fn directive(&self, prefix_used: u64) -> ShedDirective {
        self.ensure_fresh();
        let level = self.level();
        let planned = self.inner.prefix_planned.load(Ordering::Acquire);
        self.inner.prefix_used.store(prefix_used, Ordering::Release);
        match level {
            Level::Normal => {
                self.inner.prefix_target.store(NONE, Ordering::Release);
                ShedDirective { level, prefix_budget: None, drop_conversation: false }
            }
            Level::Shed => {
                let now = self.now_ms();
                let last = self.inner.last_shed_ms.load(Ordering::Acquire);
                let current = self.inner.prefix_target.load(Ordering::Acquire);
                let target = if current == NONE || now.saturating_sub(last) >= 1000 {
                    let base = if current == NONE { prefix_used.min(planned) } else { current.min(prefix_used) };
                    let next = base / 4 * 3;
                    self.inner.prefix_target.store(next, Ordering::Release);
                    self.inner.last_shed_ms.store(now, Ordering::Release);
                    self.inner.counters.shed_steps.fetch_add(1, Ordering::Relaxed);
                    next
                } else {
                    current
                };
                ShedDirective { level, prefix_budget: Some(target), drop_conversation: true }
            }
            Level::Reject => {
                self.inner.prefix_target.store(0, Ordering::Release);
                ShedDirective { level, prefix_budget: Some(0), drop_conversation: true }
            }
        }
    }

    pub fn note_prefix_used(&self, bytes: u64) {
        self.inner.prefix_used.store(bytes, Ordering::Release);
    }
    pub fn note_evicted(&self, bytes: u64) {
        self.inner.counters.evicted_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    // ---- the sealed memfd ---------------------------------------------------------------------------------------

    /// Map the sealed archive, lock it when the limits allow, and keep the mapping for the residency guard.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn guard_archive(&self, fd: std::os::fd::BorrowedFd<'_>, len: u64) -> Result<LockReport, Refusal> {
        self.guard_archive_extents(fd, len, None)
    }

    /// [`Self::guard_archive`] for a sparse memfd: `extents` are the `(offset, len)` ranges that hold data, everything else of the
    /// `len`-byte descriptor is a hole. Only the extents are locked and healed (locking or populating a hole allocates zero
    /// pages for it, which would turn the sparse copy back into the full archive), the lock limit is judged against their
    /// size, and the report says so. `None` is the whole archive.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn guard_archive_extents(&self, fd: std::os::fd::BorrowedFd<'_>, len: u64, extents: Option<&[crate::lock::Span]>) -> Result<LockReport, Refusal> {
        let started = Instant::now();
        let facts = self.probe();
        let mode = self.inner.cfg.lock_mode;
        if let Some(spans) = extents
            && let Err(why) = crate::lock::check_spans(spans, len)
        {
            return Err(Refusal { code: "memlock", message: format!("the sparse archive extents are invalid: {why}"), numbers: vec![("archive".to_owned(), len)], advice: vec![] });
        }
        // the bytes that are resident and have to be locked
        let resident = extents.map_or(len, crate::lock::spans_bytes);
        let extent_bytes = extents.map(crate::lock::spans_bytes);
        let decision = plan_lock(mode, resident, facts.memlock, &facts.status);
        // Map a private READ-ONLY reopen of the descriptor, never the descriptor itself: a write-sealed memfd refuses a shared
        // mapping that could become writable (EPERM on kernels up to 5.15 when the description is read-write), and a read-only
        // description can never become writable, so the mapping is allowed everywhere and is immutable by construction.
        let readonly = {
            use std::os::fd::AsRawFd;
            std::fs::OpenOptions::new().read(true).open(format!("/proc/self/fd/{}", fd.as_raw_fd()))
        };
        let mapped = match &readonly {
            Ok(file) => {
                use std::os::fd::AsFd as _;
                crate::lock::FdMapping::map_readonly(file.as_fd(), usize::try_from(len).unwrap_or(usize::MAX))
            }
            Err(e) => Err(std::io::Error::new(e.kind(), format!("cannot reopen the descriptor read-only: {e}"))),
        };
        let mut mapping = match mapped {
            Ok(m) => m,
            Err(e) => {
                let report = LockReport {
                    mode,
                    decision,
                    outcome: LockOutcome::NotAttempted { why: format!("mmap of the archive failed: {e}") },
                    mapping_bytes: 0,
                    extent_bytes,
                    memlock_soft: facts.memlock.map(|m| m.0),
                    memlock_hard: facts.memlock.map(|m| m.1),
                    millis: started.elapsed().as_secs_f64() * 1e3,
                };
                self.log(&format!("WARNING: cannot map the sealed KAR memfd for the residency guard: {e}"));
                if mode == LockMode::Require {
                    return Err(Refusal { code: "memlock", message: format!("mmap of the archive failed: {e}"), numbers: vec![], advice: vec![] });
                }
                return Ok(report);
            }
        };
        let outcome = match &decision {
            LockDecision::Off => LockOutcome::NotAttempted { why: "LELEKA_MEMORY_LOCK=off".into() },
            LockDecision::Insufficient { need, soft, hard, advice } => {
                let why = format!(
                    "RLIMIT_MEMLOCK soft {} MiB / hard {} MiB cannot cover {} MiB",
                    soft >> 20,
                    if *hard == u64::MAX { "unlimited".into() } else { (hard >> 20).to_string() },
                    need >> 20
                );
                self.log(&format!("WARNING: the sealed KAR memfd ({}) stays swappable: {why}. To keep it resident: {}", gib(resident), advice.join(" | ")));
                LockOutcome::NotAttempted { why }
            }
            LockDecision::Attempt { raise_soft_to } => {
                if let Some(to) = raise_soft_to
                    && let Err(e) = crate::lock::raise_memlock_soft(*to) {
                        self.log(&format!("WARNING: could not raise the soft RLIMIT_MEMLOCK to {} MiB: {e}", to >> 20));
                    }
                let policy = self.policy();
                let swapped = self.mapping_swapped(&mapping).unwrap_or(0);
                let src = self.inner.src.clone();
                let allow = |n: u64| {
                    // a swapped-out chunk is read back into RAM: keep the hard floor + reserve
                    let need = if swapped > 0 { n } else { 0 };
                    HostFacts::probe(&*src).effective_available().is_none_or(|a| a.saturating_sub(need) >= policy.hard_floor + policy.reserve)
                };
                let outcome = match extents {
                    Some(spans) => mapping.lock_ranges(spans, GIB, allow),
                    None => mapping.lock(GIB, allow),
                };
                match &outcome {
                    LockOutcome::Locked { bytes } => self.log(&format!("sealed KAR memfd locked in RAM: {} (mlock, never swapped)", gib(*bytes))),
                    LockOutcome::Partial { locked, why, .. } => self.log(&format!("WARNING: sealed KAR memfd lock stopped at {} of {}: {why}", gib(*locked), gib(len))),
                    LockOutcome::NotAttempted { why } => self.log(&format!("sealed KAR memfd lock not attempted: {why}")),
                }
                outcome
            }
        };
        let report = LockReport {
            mode,
            decision: decision.clone(),
            outcome: outcome.clone(),
            mapping_bytes: len,
            extent_bytes,
            memlock_soft: facts.memlock.map(|m| m.0),
            memlock_hard: facts.memlock.map(|m| m.1),
            millis: started.elapsed().as_secs_f64() * 1e3,
        };
        if mode == LockMode::Require && !matches!(outcome, LockOutcome::Locked { .. }) {
            let (numbers, advice) = match &decision {
                LockDecision::Insufficient { need, soft, hard, advice } => (
                    vec![("needed to lock".to_owned(), *need), ("RLIMIT_MEMLOCK soft".to_owned(), *soft), ("RLIMIT_MEMLOCK hard".to_owned(), *hard)],
                    advice.clone(),
                ),
                _ => (vec![("archive".to_owned(), resident)], vec![]),
            };
            return Err(Refusal { code: "memlock", message: format!("LELEKA_MEMORY_LOCK=require but the sealed KAR memfd could not be locked ({outcome:?})"), numbers, advice });
        }
        *lock(&self.inner.guarded) = Some(Guarded { mapping, report: report.clone(), extents: extents.map(<[_]>::to_vec), cursor: 0, last_swapped: 0, warned_swapped: 0, last_check: None, last: None });
        Ok(report)
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn mapping_swapped(&self, mapping: &crate::lock::FdMapping) -> Option<u64> {
        let text = self.inner.src.read("/proc/self/smaps").ok()?;
        residency_from_smaps(&text, mapping.start(), mapping.len()).map(|r| r.swapped_bytes)
    }

    /// Read the swap state of the archive mapping; warn when pages are swapped; pull them back when allowed.
    /// Returns the swapped bytes found (0 when no mapping is guarded).
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn residency_tick(&self) -> u64 {
        let policy = self.policy();
        let mut slot = lock(&self.inner.guarded);
        let Some(g) = slot.as_mut() else { return 0 };
        let started = Instant::now();
        let Some(text) = self.inner.src.read("/proc/self/smaps").ok() else { return 0 };
        let Some(r) = residency_from_smaps(&text, g.mapping.start(), g.mapping.len()) else { return 0 };
        let read_ms = started.elapsed().as_secs_f64() * 1e3;
        g.last = Some(r);
        g.last_check = Some(Instant::now());
        g.last_swapped = r.swapped_bytes;
        if r.swapped_bytes >= 64 * MIB && r.swapped_bytes.abs_diff(g.warned_swapped) >= 64 * MIB {
            g.warned_swapped = r.swapped_bytes;
            self.log(&format!(
                "WARNING: {} MiB of the sealed KAR memfd are swapped out ({} of {} resident, locked {} MiB; smaps read {read_ms:.0} ms): PLE reads fault from swap until they are pulled back{}",
                r.swapped_bytes >> 20,
                gib(r.rss_bytes),
                gib(r.mapping_bytes),
                r.locked_bytes >> 20,
                if self.inner.cfg.heal { "; healing" } else { "" }
            ));
        } else if r.swapped_bytes < 64 * MIB {
            g.warned_swapped = 0;
        }
        if self.inner.cfg.heal && r.swapped_bytes >= 16 * MIB && self.level() == Level::Normal {
            let budget = self.inner.cfg.heal_bytes_per_tick.min(r.swapped_bytes.max(GIB));
            let ok = HostFacts::probe(&*self.inner.src)
                .effective_available()
                .is_some_and(|a| a.saturating_sub(budget.min(r.swapped_bytes)) >= policy.soft_floor + policy.reserve);
            if ok {
                let mut done = 0;
                match g.extents.clone() {
                    // a sparse archive: walk the concatenation of the extents, never a hole
                    Some(spans) => {
                        let total = crate::lock::spans_bytes(&spans);
                        while done < budget && done < total {
                            if g.cursor >= total {
                                g.cursor = 0;
                            }
                            let want = (256 * MIB).min(budget - done);
                            let Some((offset, piece)) = crate::lock::compact_piece(&spans, g.cursor, want) else { break };
                            // whole pages; the last page of the last extent may be partial and is rounded up by the kernel
                            let n = if g.cursor + piece == total || piece < 4096 { piece } else { piece / 4096 * 4096 };
                            if g.mapping.populate(offset, n).is_err() {
                                break;
                            }
                            g.cursor += n;
                            done += n;
                        }
                    }
                    None => {
                        let total = g.mapping.len();
                        while done < budget && done < total {
                            if g.cursor >= total {
                                g.cursor = 0;
                            }
                            let n = (256 * MIB).min(total - g.cursor).min(budget - done) / 4096 * 4096;
                            if n == 0 {
                                break;
                            }
                            if g.mapping.populate(g.cursor, n).is_err() {
                                break;
                            }
                            g.cursor += n;
                            done += n;
                        }
                    }
                }
                self.inner.counters.heal_bytes.fetch_add(done, Ordering::Relaxed);
                self.inner.counters.heal_runs.fetch_add(1, Ordering::Relaxed);
            }
        }
        r.swapped_bytes
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    pub fn residency_tick(&self) -> u64 {
        0
    }

    // ---- report -----------------------------------------------------------------------------------------------

    pub fn report(&self) -> serde_json::Value {
        let facts = self.probe();
        let monitor = lock(&self.inner.monitor);
        let policy = self.policy();
        let level = self.level();
        let c = &self.inner.counters;
        let planned = self.inner.prefix_planned.load(Ordering::Acquire);
        let target = self.inner.prefix_target.load(Ordering::Acquire);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let archive = lock(&self.inner.guarded).as_ref().map(|g| json!({"lock": g.report, "residency": g.last, "heal": {"cursor": g.cursor}}));
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let archive: Option<serde_json::Value> = None;
        json!({
            "version": 1,
            "uptime_ms": self.now_ms(),
            "gate": {
                "level": level.as_str(),
                "since_ms": self.inner.since_ms.load(Ordering::Acquire),
                "reason": &*lock(&self.inner.reason),
                "retry_after_secs": if level == Level::Normal { 0 } else { monitor.retry_after_secs() },
                "available_bytes": self.available_cached(),
                "soft_floor_bytes": policy.soft_floor,
                "hard_floor_bytes": policy.hard_floor,
            },
            "policy": policy,
            "config": {"sample_interval_ms": self.inner.cfg.sample_interval_ms, "lock_mode": self.inner.cfg.lock_mode, "heal": self.inner.cfg.heal},
            "plan": self.plan(),
            "host": {
                "mem_total": facts.meminfo.mem_total,
                "mem_available": facts.meminfo.mem_available,
                "effective_available": facts.effective_available(),
                "swap_total": facts.meminfo.swap_total,
                "swap_free": facts.meminfo.swap_free,
                "shmem": facts.meminfo.shmem,
                "mlocked": facts.meminfo.mlocked,
                "cgroup": facts.cgroup,
                "psi": facts.psi,
                "memlock": facts.memlock,
                "wsl": facts.wsl,
                "kernel": facts.kernel,
            },
            "process": {
                "rss": facts.status.vm_rss, "swap": facts.status.vm_swap, "pinned": facts.status.vm_pin, "locked": facts.status.vm_lck,
                "threads": facts.status.threads, "fds": facts.open_fds,
            },
            "observed": monitor.observed,
            "caches": {
                "prefix": {"planned_bytes": planned, "shed_target_bytes": if target == NONE { serde_json::Value::Null } else { json!(target) }, "used_bytes": self.inner.prefix_used.load(Ordering::Acquire)},
            },
            "counters": {
                "admitted": c.admitted.load(Ordering::Relaxed),
                "rejected_memory_pressure": c.rejected_pressure.load(Ordering::Relaxed),
                "rejected_context": c.rejected_context.load(Ordering::Relaxed),
                "shed_steps": c.shed_steps.load(Ordering::Relaxed),
                "evicted_bytes": c.evicted_bytes.load(Ordering::Relaxed),
                "samples": c.samples.load(Ordering::Relaxed),
                "level_changes": c.level_changes.load(Ordering::Relaxed),
                "heal_bytes": c.heal_bytes.load(Ordering::Relaxed),
                "heal_runs": c.heal_runs.load(Ordering::Relaxed),
            },
            "archive": archive,
            "inventory": self.inventory().to_json(),
            "ledger": self.inner.ledger.to_json(),
            "vram": &*lock(&self.inner.vram),
            "plan_check": lock(&self.inner.post_load).map(|(p, a)| json!({"predicted_available_after_fixed": p, "actual_available_after_open": a, "error_bytes": i128::from(a) - i128::from(p)})),
            "transitions": &*lock(&self.inner.transitions),
        })
    }

    /// Render the report into the cell [`published_report`] reads.
    pub fn publish(&self) {
        if let Ok(text) = serde_json::to_string(&self.report()) {
            *PUBLISHED.lock().unwrap_or_else(|p| p.into_inner()) = Some(text);
        }
    }

    // ---- sampler -----------------------------------------------------------------------------------------------

    /// Start the sampler thread (pressure level and report, every interval) and the residency-guard thread (the smaps read of
    /// the memfd mapping costs up to a second for 55 GB, which must not delay a pressure sample). Both stop when the guard is
    /// dropped.
    pub fn spawn_sampler(&self) -> SamplerGuard {
        fn nap(inner: &Inner, total: Duration) {
            let mut slept = Duration::ZERO;
            while slept < total && !inner.stop.load(Ordering::Acquire) {
                let step = Duration::from_millis(50).min(total - slept);
                std::thread::sleep(step);
                slept += step;
            }
        }
        self.inner.stop.store(false, Ordering::Release);
        let me = self.clone();
        let sampler = std::thread::Builder::new()
            .name("leleka-memory".into())
            .spawn(move || {
                let interval = Duration::from_millis(me.inner.cfg.sample_interval_ms);
                while !me.inner.stop.load(Ordering::Acquire) {
                    // a panic in one round (a malformed /proc read, a poisoned state) must not end the thread that lifts a pressure level
                    let round = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        me.sample_now();
                        me.publish();
                    }));
                    if round.is_err() {
                        me.log("WARNING: the memory sampler round panicked; continuing");
                    }
                    nap(&me.inner, interval);
                }
            })
            .ok();
        let me = self.clone();
        let guard = std::thread::Builder::new()
            .name("leleka-memory-guard".into())
            .spawn(move || {
                let every = Duration::from_millis(me.inner.cfg.residency_every_ms);
                while !me.inner.stop.load(Ordering::Acquire) {
                    let round = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.residency_tick()));
                    if round.is_err() {
                        me.log("WARNING: the memfd residency round panicked; continuing");
                    }
                    nap(&me.inner, every);
                }
            })
            .ok();
        SamplerGuard { inner: self.inner.clone(), handles: sampler.into_iter().chain(guard).collect() }
    }
}

/// Stops the sampler thread when dropped.
pub struct SamplerGuard {
    inner: Arc<Inner>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for SamplerGuard {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::FakeProc;
    use std::sync::RwLock;

    /// A host whose meminfo the test can change under the governor.
    struct Live(RwLock<FakeProc>);
    impl ProcSource for Live {
        fn read(&self, path: &str) -> std::io::Result<String> {
            self.0.read().unwrap().read(path)
        }
        fn count_entries(&self, path: &str) -> std::io::Result<usize> {
            self.0.read().unwrap().count_entries(path)
        }
    }
    fn live(avail_gib: u64) -> Arc<Live> {
        let mut p = FakeProc::default();
        p.set("/proc/meminfo", &format!("MemTotal: {} kB\nMemAvailable: {} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n", 121 * 1024 * 1024, avail_gib * 1024 * 1024));
        p.set("/proc/self/status", "VmRSS: 1000 kB\nThreads: 3\n");
        Arc::new(Live(RwLock::new(p)))
    }
    fn set_avail(h: &Live, avail_mib: u64) {
        h.0.write().unwrap().set("/proc/meminfo", &format!("MemTotal: {} kB\nMemAvailable: {} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n", 121 * 1024 * 1024, avail_mib * 1024));
    }
    fn governor(host: Arc<Live>) -> Governor {
        let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
        cfg.log = false;
        let g = Governor::new(cfg, host);
        g.set_prefix_budget(8 * GIB);
        g
    }
    const SHAPE: RequestShape = RequestShape { prompt_tokens: 1000, max_new_tokens: 100, max_context: 262_144 };

    #[test]
    fn requests_are_admitted_with_room_and_context_errors_are_400s() {
        let h = live(20);
        let g = governor(h);
        assert_eq!(g.admit(&SHAPE), Admission::Admit);
        let Admission::Refuse(r) = g.admit(&RequestShape { prompt_tokens: 262_144, ..SHAPE }) else { panic!() };
        assert_eq!((r.status, r.code), (400, "context_length_exceeded"));
        assert!(r.message.contains("262144"), "{}", r.message);
        let Admission::Refuse(r) = g.admit(&RequestShape { prompt_tokens: u64::MAX, max_new_tokens: u64::MAX, ..SHAPE }) else { panic!() };
        assert_eq!(r.status, 400, "overflow must not wrap into an admit");
    }

    #[test]
    fn shedding_runs_in_order_prefix_cache_first_then_reject_with_retry_after() {
        let h = live(20);
        let g = governor(h.clone());
        assert_eq!(g.directive(8 * GIB), ShedDirective { level: Level::Normal, prefix_budget: None, drop_conversation: false });
        // below the 4 GiB soft floor: shed in steps of a quarter, one step per second
        set_avail(&h, 3 * 1024);
        let t = g.sample_at(1000).unwrap();
        assert_eq!(t.to, Level::Shed);
        let d = g.directive(8 * GIB);
        assert_eq!(d.level, Level::Shed);
        assert_eq!(d.prefix_budget, Some(6 * GIB));
        assert!(d.drop_conversation);
        assert_eq!(g.directive(6 * GIB).prefix_budget, Some(6 * GIB), "no second step within the same second");
        // requests are still served while only shedding
        assert_eq!(g.admit(&SHAPE), Admission::Admit);
        // below the hard floor: everything goes, new requests are refused with Retry-After
        set_avail(&h, 1024);
        assert_eq!(g.sample_at(2000).unwrap().to, Level::Reject);
        assert_eq!(g.directive(6 * GIB).prefix_budget, Some(0));
        let Admission::Refuse(r) = g.admit(&SHAPE) else { panic!("must refuse") };
        assert_eq!((r.status, r.code), (503, "memory_pressure"));
        assert!(r.retry_after_secs >= 5);
        // memory comes back: three calm samples per step down, then the configured budget is restored
        set_avail(&h, 30 * 1024);
        for i in 0..3 {
            g.sample_at(3000 + i * 1000);
        }
        assert_eq!(g.level(), Level::Shed);
        for i in 0..3 {
            g.sample_at(7000 + i * 1000);
        }
        assert_eq!(g.level(), Level::Normal);
        assert_eq!(g.directive(0).prefix_budget, None, "the configured budget is restored");
        assert_eq!(g.admit(&SHAPE), Admission::Admit);
    }

    #[test]
    fn a_request_whose_own_transient_would_cross_the_hard_floor_is_refused_before_it_starts() {
        // 2.1 GiB available: above the 2 GiB hard floor, but the 256 MiB transient of a request would cross it
        let h = live(20);
        let g = governor(h.clone());
        set_avail(&h, 2150);
        let Admission::Refuse(r) = g.admit(&SHAPE) else { panic!("must refuse") };
        assert_eq!(r.code, "memory_pressure");
        assert!(r.message.contains("hard floor"), "{}", r.message);
    }

    #[test]
    fn counters_and_report_json_describe_the_decisions() {
        let h = live(20);
        let g = governor(h.clone());
        g.admit(&SHAPE);
        set_avail(&h, 1024);
        g.sample_at(1000);
        g.admit(&SHAPE);
        g.admit(&RequestShape { prompt_tokens: 999_999, ..SHAPE });
        let j = g.report();
        assert_eq!(j["version"], 1);
        assert_eq!(j["gate"]["level"], "reject");
        assert!(j["gate"]["retry_after_secs"].as_u64().unwrap() >= 5);
        assert_eq!(j["counters"]["admitted"], 1);
        assert_eq!(j["counters"]["rejected_memory_pressure"], 1);
        assert_eq!(j["counters"]["rejected_context"], 1);
        assert_eq!(j["transitions"].as_array().unwrap().len(), 1);
        assert_eq!(j["policy"]["soft_floor"], 4 * GIB);
        g.publish();
        assert!(published_report().unwrap().contains("\"gate\""));
    }

    #[test]
    fn env_overrides_are_validated_not_ignored() {
        let env = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, String)> = pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
            move |k: &str| owned.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
        };
        let cfg = GovernorConfig::from_env(121 * GIB, false, &env(&[("LELEKA_MEMORY_SOFT_FLOOR_MIB", "19000"), ("LELEKA_MEMORY_HARD_FLOOR_MIB", "16000"), ("LELEKA_MEMORY_LOCK", "require")])).unwrap();
        assert_eq!((cfg.policy.soft_floor, cfg.policy.hard_floor, cfg.lock_mode), (19000 * MIB, 16000 * MIB, LockMode::Require));
        for bad in [
            &[("LELEKA_MEMORY_SOFT_FLOOR_MIB", "lots")][..],
            &[("LELEKA_MEMORY_LOCK", "maybe")][..],
            &[("LELEKA_MEMORY_CACHE_SHARE_PERCENT", "0")][..],
            &[("LELEKA_MEMORY_HARD_FLOOR_MIB", "9000"), ("LELEKA_MEMORY_SOFT_FLOOR_MIB", "8000")][..],
        ] {
            assert!(GovernorConfig::from_env(121 * GIB, false, &env(bad)).is_err(), "{bad:?}");
        }
        assert!(GovernorConfig::from_env(121 * GIB, false, &|_| None).is_ok());
    }

    #[test]
    fn a_dead_sampler_cannot_leave_the_gate_stuck_closed() {
        let h = live(20);
        let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
        cfg.log = false;
        cfg.sample_interval_ms = 50;
        let g = Governor::new(cfg, h.clone());
        set_avail(&h, 1024);
        g.sample_at(0);
        assert_eq!(g.level(), Level::Reject);
        // the sampler thread is gone (never started here) and the memory is back: the requests themselves drive the monitor
        set_avail(&h, 30 * 1024);
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut admitted = false;
        while Instant::now() < deadline {
            if g.admit(&SHAPE) == Admission::Admit {
                admitted = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(60));
        }
        assert!(admitted, "a stale reject outlived the sampler");
    }

    #[test]
    #[cfg_attr(miri, ignore = "wall-clock thread timing")]
    fn the_sampler_thread_samples_publishes_and_stops_on_drop() {
        let h = live(20);
        let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
        cfg.log = false;
        cfg.sample_interval_ms = 50;
        let g = Governor::new(cfg, h.clone());
        let guard = g.spawn_sampler();
        std::thread::sleep(Duration::from_millis(300));
        assert!(g.report()["counters"]["samples"].as_u64().unwrap() >= 2);
        set_avail(&h, 1024);
        let deadline = Instant::now() + Duration::from_secs(5);
        while g.level() != Level::Reject && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(g.level(), Level::Reject, "the sampler thread must notice the drop on its own");
        drop(guard);
        let n = g.report()["counters"]["samples"].as_u64().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(g.report()["counters"]["samples"].as_u64().unwrap(), n, "no sampling after drop");
    }
}
