//! StackConfig (defaults, KV footprint, capacity and context validation), TtftMarks (the time-to-first-token marks of
//! a request), the prefill loan ladder helpers and the byte sizes of parked stack state and blocks.

use super::{
    ADMITTED_CAPACITIES, AnyClock, ByteSize, CPU_WORKERS, Clock, ConversationConfig, DEFAULT_CAPACITY, Error,
    ExpertTierConfig, KvFormat, LoanTier, PlanError, PrefillLayoutOptions, Result, ServeFailure, StackBlock,
    StackConfig, StackState, TtftMarks,
};
use leleka_context::geometry::QsaGeometry;

impl Default for TtftMarks {
    fn default() -> Self {
        Self { started: None, resumed: f64::NAN, prefilled: f64::NAN, assembled: f64::NAN, first_round: f64::NAN }
    }
}
impl TtftMarks {
    pub(super) fn start(clock: &impl Clock) -> Self {
        Self { started: Some(clock.now()), ..Self::default() }
    }
    pub(super) fn since(&self, clock: &impl Clock) -> f64 {
        self.started.map_or(f64::NAN, |at| clock.since(at).as_secs_f64() * 1e3)
    }
    /// The first round of the request delivered tokens: mark it once.
    pub(super) fn note_first_round(&mut self, clock: &impl Clock) {
        if self.first_round.is_nan() {
            self.first_round = self.since(clock);
        }
    }
    pub(super) fn as_array(&self) -> [f64; 4] {
        [self.resumed, self.prefilled, self.assembled, self.first_round]
    }
}
impl StackConfig {
    pub(crate) fn new(max_context: i64, settings: &crate::settings::Settings) -> Self {
        let serve = &settings.serve;
        Self {
            memory: leleka_memory::MemoryServices::new(),
            capacity: DEFAULT_CAPACITY,
            max_context,
            rt_directory: None,
            coupled: settings.decode.coupled,
            // LELEKA_ORIGINAL_SERVE_CPU_WORKERS: experiment knob (the Original's default on this host is 15)
            // LELEKA_CPU_POOL_PLAN=on: when the count is not set, the plan of `native-cpu-expert::pool_plan`
            // (physical cores but the host's, hybrid and quota aware) instead
            // of the constant 15 (opt-in: the same 15 on the server's 16-core CPU, not measured on any other)
            cpu_workers: serve.cpu_workers.unwrap_or_else(|| {
                if serve.cpu_pool_plan { leleka_native_cpu_expert::pool_plan::default_workers() } else { CPU_WORKERS }
            }),
            settle_state: false,
            kv_format: KvFormat::Int8,
            kv_resident: leleka_cuda_driver::KV_RESIDENT_DEFAULT_CELLS,
            conversation: Some(ConversationConfig::original().with_reread(settings.kv.ckpt_reread)),
            prefix: None,
            clock: AnyClock::System,
            expert_tier: ExpertTierConfig::off(),
            loan_tiers: serve.prefill_loan_tiers,
        }
    }
    /// The streamed KV of this configuration over `serving` and the `qsa_layers` sparse attention layers of the model
    /// (`None` when the window is not servable).
    pub(crate) fn kv_footprint(
        &self,
        serving: QsaGeometry,
        qsa_layers: usize,
    ) -> Option<leleka_context::geometry::KvStreamFootprint> {
        serving.kv_stream_footprint(self.kv_resident, qsa_layers).ok()
    }
    /// Whether the resident window fits the serving context: it does not depend on how many layers share it.
    fn window_servable(&self, serving: QsaGeometry) -> bool {
        self.kv_footprint(serving, 1).is_some()
    }
    fn capacity_invalid(&self, serving: QsaGeometry) -> bool {
        !ADMITTED_CAPACITIES.contains(&self.capacity) || !self.window_servable(serving) || self.capacity > 8192
    }
    fn context_invalid(&self, serving_cells: u64) -> bool {
        self.max_context < 1 || self.max_context as u64 > serving_cells || !(1..=64).contains(&self.cpu_workers)
    }
    /// `serving`: the geometry of the serving context of the binding the stack is opened over (its cell count is the
    /// ceiling of `max_context`).
    pub(crate) fn validate(&self, serving: QsaGeometry) -> Result<()> {
        if self.kv_format != KvFormat::Int8 {
            return Err(Error::Unsupported(super::super::contract::Stage::Session));
        }
        if self.capacity_invalid(serving) || self.context_invalid(serving.cells() as u64) {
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
