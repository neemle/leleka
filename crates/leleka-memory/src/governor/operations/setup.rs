//! Construction of `Governor` (inventory, ledger, plan, host source), the process-wide instance, the startup budget log
//! and the read accessors of its state.
//! Apart from `admission`, which holds what runs per request.

use super::{
    AnyClock, Arc, AtomicBool, AtomicU8, AtomicU64, Census, Clock, Counters, GLOBAL, Governor, GovernorConfig,
    HostFacts, Inner, Inventory, Ledger, Level, MIB, MemoryPressure, Monitor, Mutex, NONE, Ordering, Plan, Policy,
    ProcPressure, ProcSource, Refusal, Sample, Transition, TransitionRecord, TrimStats, VecDeque, gib, lock,
};

impl Inner {
    fn new(cfg: GovernorConfig, src: impl MemoryPressure + 'static, clock: AnyClock) -> Self {
        let policy0 = cfg.policy;
        Self {
            monitor: Mutex::new(Monitor::new(policy0)),
            policy: Mutex::new(policy0),
            cfg,
            src: Arc::new(src),
            epoch: clock.now(),
            ledger: Ledger::with_clock(clock.clone()),
            clock,
            plan: Mutex::new(None),
            level: AtomicU8::new(Level::Normal as u8),
            reason: Mutex::new("startup".into()),
            available: AtomicU64::new(NONE),
            sampled_at_ms: AtomicU64::new(0),
            prefix_planned: AtomicU64::new(0),
            prefix_target: AtomicU64::new(NONE),
            prefix_used: AtomicU64::new(0),
            last_shed_ms: AtomicU64::new(0),
            trim: TrimStats::new(),
            since_ms: AtomicU64::new(0),
            transitions: Mutex::new(VecDeque::new()),
            counters: Counters::default(),
            vram: Mutex::new(None),
            post_load: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            guarded: Mutex::new(None),
            stop: AtomicBool::new(false),
        }
    }
}

impl Governor {
    pub fn new(cfg: GovernorConfig, src: Arc<dyn ProcSource + Send + Sync>) -> Self {
        Self::with_parts(cfg, ProcPressure(src), AnyClock::System)
    }

    /// A governor over any [`MemoryPressure`] on the system clock.
    pub fn with_pressure(cfg: GovernorConfig, pressure: impl MemoryPressure + 'static) -> Self {
        Self::with_parts(cfg, pressure, AnyClock::System)
    }

    /// A governor over any [`MemoryPressure`] and any clock: the composition root, and the way a test scripts both.
    pub fn with_parts(cfg: GovernorConfig, pressure: impl MemoryPressure + 'static, clock: AnyClock) -> Self {
        Self {
            inner: Arc::new(Inner::new(cfg, pressure, clock)),
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            pages: None,
        }
    }

    /// [`Self::with_parts`] plus the adapter that maps, locks and inspects the pages of the sealed archive.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn with_page_locking(
        cfg: GovernorConfig,
        pressure: impl MemoryPressure + 'static,
        clock: AnyClock,
        pages: crate::lock::SharedPageLocking,
    ) -> Self {
        Self { pages: Some(pages), ..Self::with_parts(cfg, pressure, clock) }
    }

    /// Make this the process-wide governor (the first install wins; later ones are returned unchanged).
    pub fn install(self) -> &'static Governor {
        GLOBAL.get_or_init(|| self)
    }
    pub fn global() -> Option<&'static Governor> {
        GLOBAL.get()
    }

    /// Replace the pressure floors at run time (diagnostics and the shed tests: move the thresholds next to the memory
    /// the host has now, so the whole shed path runs without ever approaching the real limit). `hard < soft` is
    /// required.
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
        self.inner.src.facts()
    }
    pub fn census(&self) -> Census {
        Census::take(&*self.inner.src)
    }
    pub(in super::super) fn now_ms(&self) -> u64 {
        self.inner.clock.since(self.inner.epoch).as_millis() as u64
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

    /// Plan the budget (or refuse), log the plan, register the expected size of every fixed item in the inventory and
    /// keep the plan for the report.
    pub fn startup(&self, input: &crate::plan::PlanInput) -> Result<Plan, Refusal> {
        let plan = match crate::plan::plan(input) {
            Ok(plan) => plan,
            Err(refusal) => {
                self.log(&format!("REFUSING TO START: {refusal}"));
                return Err(refusal);
            }
        };
        self.register_planned_items(&plan);
        self.log_budget(&plan);
        for note in &plan.notes {
            self.log(&format!("note: {note}"));
        }
        self.set_plan(plan.clone());
        Ok(plan)
    }

    /// Every fixed item of the plan goes into the inventory with its expected size.
    fn register_planned_items(&self, plan: &Plan) {
        let inv = self.inventory();
        for item in &plan.fixed {
            let when = crate::inventory::When::Startup;
            let entry = crate::inventory::Entry::new("planned", &item.name, item.space, when, &item.formula);
            inv.set(entry.expected(item.bytes).swappable(false));
        }
    }

    fn log_budget(&self, plan: &Plan) {
        self.log(&format!(
            "budget: available {} - fixed {} - memfd to create {} = {} after the fixed footprint; floors soft {} / \
             hard {}; elastic {}: resident complement {}, prefix cache {}, conversation checkpoints {} ({}){}",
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
    }

    /// The device check once the device is visible (`cuMemGetInfo`): refuse or note, and keep the numbers for the
    /// report.
    pub fn check_vram(
        &self,
        vram: crate::plan::VramFacts,
        budget: u64,
        fixed_estimate: Option<u64>,
    ) -> Result<(), Refusal> {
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

    /// Compare the plan's prediction with what the host really has after the stack opened, log the error when it
    /// matters and keep it for the report (`plan_check`). Returns `actual - predicted` in bytes (negative: the
    /// footprint was bigger than planned).
    pub fn note_post_load(&self, actual_available: Option<u64>) -> Option<i64> {
        let predicted = lock(&self.inner.plan).as_ref().and_then(|p| p.available_after_fixed)?;
        let actual = actual_available?;
        *lock(&self.inner.post_load) = Some((predicted, actual));
        let error = i128::from(actual) - i128::from(predicted);
        let error = i64::try_from(error).unwrap_or(if error < 0 { i64::MIN } else { i64::MAX });
        if error.unsigned_abs() > 512 * MIB {
            self.log(&format!(
                "WARNING: the startup plan predicted {} available after the fixed footprint, the host has {} after \
                 the stack opened ({:+} MiB): the footprint constants are off, caches are sized from the measured \
                 value",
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

    /// The caller's own sample when the sampler thread has not delivered one for five intervals (it died, or was never
    /// started): a stuck `reject` must not outlive the thread that would have lifted it, so the owner thread drives the
    /// monitor itself.
    pub(in super::super) fn ensure_fresh(&self) {
        let interval = self.inner.cfg.sample_interval_ms.max(50);
        let now = self.now_ms();
        let last = self.inner.sampled_at_ms.load(Ordering::Acquire);
        if now.saturating_sub(last) > interval.saturating_mul(5)
            && self.inner.counters.samples.load(Ordering::Relaxed) > 0
        {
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
}
