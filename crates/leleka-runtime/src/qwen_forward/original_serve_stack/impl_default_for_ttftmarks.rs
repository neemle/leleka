//! Moved out of the parent module by STRA-338: impl Default_for_TtftMarks, impl TtftMarks, impl StackConfig, fn prefill_bytes, fn tier_for, fn loan_tiers_enabled ....

#[allow(unused_imports)]
use super::*;

impl Default for TtftMarks {
    fn default() -> Self {
        Self { started: None, resumed: f64::NAN, prefilled: f64::NAN, assembled: f64::NAN, first_round: f64::NAN }
    }
}
impl TtftMarks {
    pub(super) fn start() -> Self {
        Self { started: Some(Instant::now()), ..Self::default() }
    }
    pub(super) fn since(&self) -> f64 {
        self.started.map_or(f64::NAN, |at| at.elapsed().as_secs_f64() * 1e3)
    }
    pub(super) fn as_array(&self) -> [f64; 4] {
        [self.resumed, self.prefilled, self.assembled, self.first_round]
    }
}
impl StackConfig {
    pub(crate) fn new(max_context: i64) -> Self {
        Self {
            capacity: DEFAULT_CAPACITY,
            max_context,
            rt_directory: None,
            coupled: OriginalServeSettings::coupled_from_environment(),
            // LELEKA_ORIGINAL_SERVE_CPU_WORKERS: experiment knob (the Original's default on this host is 15)
            // LELEKA_CPU_POOL_PLAN=on: when the count is not set, the plan of `native-cpu-expert::pool_plan` (physical cores but the host's, hybrid and quota aware;
            // docs/upstream-port-plan.md row 2.3) instead of the constant 15 (opt-in: the same 15 on the server's 16-core CPU, not measured on any other)
            cpu_workers: std::env::var("LELEKA_ORIGINAL_SERVE_CPU_WORKERS").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=64).contains(n)).unwrap_or_else(|| {
                if std::env::var("LELEKA_CPU_POOL_PLAN").is_ok_and(|v| v == "on") { leleka_native_cpu_expert::pool_plan::default_workers() } else { CPU_WORKERS }
            }),
            settle_state: false,
            kv_format: KvFormat::Int8,
            kv_resident: leleka_cuda_driver::KV_RESIDENT_DEFAULT_CELLS,
            conversation: Some(ConversationConfig::original()),
            prefix: None,
            expert_tier: ExpertTierConfig::off(),
            loan_tiers: loan_tiers_enabled(),
        }
    }
    /// The streamed KV of this configuration (`None` when the window is not servable).
    pub(crate) fn kv_footprint(&self) -> Option<leleka_context::geometry::KvStreamFootprint> {
        leleka_cuda_driver::serving_context().geometry.kv_stream_footprint(self.kv_resident).ok()
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.kv_format != KvFormat::Int8 {
            return Err(Error::Unsupported(super::super::contract::Stage::Session));
        }
        if !ADMITTED_CAPACITIES.contains(&self.capacity)
            || self.kv_footprint().is_none()
            || self.capacity > 8192
            || self.max_context < 1
            || self.max_context as u64 > super::super::contract::serving_cells()
            || !(1..=64).contains(&self.cpu_workers)
        {
            return Err(Error::InvalidDimension);
        }
        if let Some(conversation) = &self.conversation {
            conversation.validate()?;
        }
        if let Some(prefix) = &self.prefix {
            prefix.validate(self.capacity)?;
        }
        self.expert_tier.validate()
    }
}

/// Bytes the prompt path's buffers need at `options.capacity` (what a loan must cover).
pub(super) fn prefill_bytes(options: PrefillLayoutOptions) -> Result<usize> {
    let carve = options.carve().map_err(|e| super::super::original_serve_verifier::driver_error(&e))?;
    Ok(carve.borrowed_bytes.max(carve.source_bytes_needed))
}

/// The smallest rung of the ladder that holds a chunk of `count` rows (`None`: the full loan).
pub(super) fn tier_for(tiers: &[LoanTier], count: usize) -> Option<&LoanTier> {
    tiers.iter().find(|t| count <= t.rows)
}

/// `LELEKA_PREFILL_LOAN_TIERS=1` turns the ladder on. It is OFF by default until the real-model identity gate (job p34: the final residual R of
/// every chunk equal with and without the ladder) and the paired A/B (job p35) have run (docs/prefill-throughput.md).
pub(super) fn loan_tiers_enabled() -> bool {
    std::env::var("LELEKA_PREFILL_LOAN_TIERS").is_ok_and(|v| v == "1" || v == "on")
}
impl ByteSize for StackState {
    fn byte_size(&self) -> usize {
        self.session.host_bytes() + self.draft.host_bytes()
    }
}
impl ByteSize for StackBlock {
    fn byte_size(&self) -> usize {
        self.0.host_bytes()
    }
}

pub(super) fn plan_error(error: PlanError) -> Error {
    match error {
        PlanError::InvalidInput => Error::InvalidDimension,
        PlanError::Overflow => Error::Overflow,
    }
}

pub(super) fn failure(error: Error) -> ServeFailure {
    ServeFailure::from(error)
}

/// Name the startup step in a refusal so a failed open says where it stopped.
pub(super) fn at<E: Into<ServeFailure>>(step: &'static str) -> impl FnOnce(E) -> ServeFailure {
    move |error| {
        let mut failure: ServeFailure = error.into();
        failure.detail = Some(match failure.detail.take() {
            Some(detail) => format!("{step}: {detail}"),
            None => format!("{step}: {:?}", failure.error),
        });
        failure
    }
}
