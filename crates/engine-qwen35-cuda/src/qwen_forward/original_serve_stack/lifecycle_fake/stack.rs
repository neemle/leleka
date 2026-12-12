//! `FakeStack`: the request-level seams of the stack over the scripted device.
use super::super::decode_graph_reuse::{Armed, DecodeGraphKey};
use super::super::{
    PlanLimits, PrefixConfig, PrefixServe, PromptOptions, PromptPath, PromptPlan, RequestOwners, ResumePoint,
    ServeDevice, ServeError, ServeRequest, original_serve_residency, plan_error, run_request,
};
use super::graphs::{FakeOwners, WindowToken};
use super::{CELLS, FakeBlock, FakeDevice, FakeState, GRID, GraphBook, OWNERS_AT, VOCAB};
use crate::backend::original_prompt::PromptAction;
use crate::qwen_forward::contract::Error;
use crate::qwen_forward::original_serve_engine::{
    OriginalServeEngine, OriginalServeSettings, ServeCallbacks, ServeOutcome, SpeculativeRequest, serve_request,
};
use crate::qwen_forward::original_spec_controller::SpecContext;
use crate::qwen_forward::original_spec_controller::{OriginalSpecController, SpecError};
use leleka_obs::time::{Clock, ManualClock};

/// The inputs the fake's graphs are recorded over at first.
fn first_graph_key() -> DecodeGraphKey {
    DecodeGraphKey {
        max_t: 4,
        max_cells: CELLS,
        pcie_mode: 0,
        resident_only: false,
        tier: false,
        cluster_topk: true,
        weights_epoch: 0,
        owners_epoch: 0,
    }
}

/// An `OriginalServeStack` without a GPU. The settings are mode17's with the prompt-lookup drafter off, so that every
/// drafted token comes from the scripted device: a window carries `1 + 3` rows at most.
pub(crate) struct FakeStack {
    dev: FakeDevice,
    clock: ManualClock,
    settings: OriginalServeSettings,
    controller: OriginalSpecController,
    prefix: Option<PrefixServe<FakeState, FakeBlock>>,
    capacity: usize,
    max_context: i64,
    reused: usize,
    timing: (f64, f64),
    graphs: GraphBook,
    graph_key: DecodeGraphKey,
    record_ms: u64,
    owners: Option<FakeOwners>,
    last_window: Option<WindowToken>,
}

impl FakeStack {
    /// A stack over `dev`, with the cross-session prefix cache on a `GRID` grid when `prefix` is set.
    pub(crate) fn new(dev: FakeDevice, clock: ManualClock, prefix: bool) -> Self {
        let settings = OriginalServeSettings {
            suffix_min_match: 0,
            ..OriginalServeSettings::mode17(SpecContext::trained(4096), VOCAB, false)
        };
        let cache = prefix.then(|| {
            let cfg = PrefixConfig { block_tokens: GRID, ..PrefixConfig::auto() };
            PrefixServe::new(cfg, 1024, 1 << 30, "fake").with_clock(clock.clone().into())
        });
        Self {
            dev,
            clock,
            controller: settings.controller().expect("fake controller"),
            settings,
            prefix: cache,
            capacity: 1024,
            max_context: 4096,
            reused: 0,
            timing: (0.0, 0.0),
            graphs: GraphBook::new(false),
            graph_key: first_graph_key(),
            record_ms: 0,
            owners: Some(FakeOwners { address: OWNERS_AT }),
            last_window: None,
        }
    }

    /// The prefill reallocated the QSA owners: they stand at other addresses when the next request lends them to the
    /// verifier.
    pub(crate) fn move_owners(&mut self) {
        if let Some(owners) = self.owners.as_mut() {
            owners.address += 0x1000;
        }
    }

    /// The last window the bank ran, for a test that offers it to a later generation.
    pub(crate) fn last_window(&self) -> Option<WindowToken> {
        self.last_window
    }

    /// Whether the kept set (if any) accepts `window`.
    pub(crate) fn kept_accepts(&self, window: WindowToken) -> Option<bool> {
        self.graphs.held().map(|graphs| graphs.accepts(window))
    }

    /// `LELEKA_DECODE_GRAPH_REUSE` on or off, and what recording the graph set costs on the manual clock.
    pub(crate) fn with_graph_reuse(mut self, enabled: bool, record_ms: u64) -> Self {
        self.graphs = GraphBook::new(enabled);
        self.record_ms = record_ms;
        self
    }

    /// The policy's counters, and the switch for the next re-arm to refuse.
    pub(crate) fn graphs(&mut self) -> &mut GraphBook {
        &mut self.graphs
    }

    /// The inputs the next request's graphs are keyed on (a test changes one between requests).
    pub(crate) fn graph_key(&mut self) -> &mut DecodeGraphKey {
        &mut self.graph_key
    }

    /// Checkpoint hits the prefix cache has counted.
    pub(crate) fn prefix_hits(&self) -> u64 {
        self.prefix.as_ref().map_or(0, |p| p.stats().hits)
    }

    /// Checkpoints the prefix cache holds.
    pub(crate) fn prefix_nodes(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.node_count())
    }

    fn plan_options(&self, resume: usize) -> PromptOptions {
        let grid = match &self.prefix {
            Some(p) if resume.is_multiple_of(p.block_tokens()) => p.block_tokens(),
            _ => 0,
        };
        PromptOptions {
            context_tokens: self.max_context as usize,
            prompt_cache: false,
            turn_token: None,
            root_min: 0,
            short_read: 64,
            force_batched: true,
            verify_width: 4,
            auto_max: 8192,
            grid,
        }
    }

    /// `prefill_actions`: the plan's chunks, one transaction each, then the position check.
    fn read_prompt(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), SpecError> {
        let n = request.prompt.len();
        if n < 2 {
            return Ok(());
        }
        let tokens: Vec<u32> = request.prompt.iter().map(|&t| t as u32).collect();
        let plan = self.plan(&tokens, resume)?;
        for action in plan {
            if action.path == PromptPath::FinalSeed {
                break;
            }
            self.read_action(&request.prompt, &action, cancel)?;
        }
        if self.dev.position() != n as u64 - 1 {
            return Err(Error::IdentityMismatch.into());
        }
        self.after_prefill(&request.prompt);
        Ok(())
    }

    fn plan<'t>(&self, tokens: &'t [u32], resume: usize) -> Result<PromptPlan<'t>, SpecError> {
        let options = self.plan_options(resume);
        let plan = PromptPlan::new_in_context(
            leleka_context::geometry::TRAINED_CELLS as u64,
            tokens,
            ResumePoint::at(resume),
            None,
            PlanLimits::new(options, self.capacity),
        );
        plan.map_err(plan_error).map_err(SpecError::Forward)
    }

    fn read_action(
        &mut self,
        prompt: &[i32],
        action: &PromptAction,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), SpecError> {
        let PromptPath::Batched { .. } = action.path else {
            return Err(Error::IdentityMismatch.into());
        };
        if self.dev.position() != action.first as u64 {
            return Err(Error::IdentityMismatch.into());
        }
        if cancel() {
            return Err(SpecError::Cancelled);
        }
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.before_chunk(action.first);
        }
        self.dev.read_chunk(&prompt[action.first..action.first + action.count], action.first)?;
        self.after_chunk(prompt, action.first + action.count);
        Ok(())
    }

    /// `prefix_after_chunk`: a checkpoint that cannot be built costs the cache, never the request.
    fn after_chunk(&mut self, prompt: &[i32], end: usize) {
        if let Some(prefix) = self.prefix.as_mut()
            && prefix.after_chunk(&mut self.dev, prompt, end).is_err()
        {
            prefix.invalidate();
        }
    }

    fn after_prefill(&mut self, prompt: &[i32]) {
        if let Some(prefix) = self.prefix.as_mut() {
            let _ = prefix.after_prefill(&mut self.dev, prompt);
        }
    }

    /// The engine, the controller and the serve loop over the device: `decode_phase` without the assembly.
    fn serve_rounds(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<ServeOutcome, SpecError> {
        self.dev.begin_decode(&request.prompt)?;
        if self.controller.is_failed() {
            self.controller = self.settings.controller()?;
        }
        let mut engine =
            OriginalServeEngine::new(self.dev.clone(), VOCAB, self.settings.max_t, self.settings.max_drafts())?;
        engine.set_min_p(request.spec_min_p)?;
        let (clock, started) = (self.clock.clone(), self.clock.now());
        let speculative = SpeculativeRequest::from_request(request);
        let callbacks = ServeCallbacks {
            emit: |tokens: &[i32]| emit(tokens),
            cancel: &mut *cancel,
            clock_ms: || clock.since(started).as_secs_f64() * 1e3,
        };
        serve_request(&mut self.controller, &mut engine, speculative, callbacks)
    }

    /// The graph set of the request (kept or recorded) over the QSA owners, the rounds over it, and the set kept again
    /// after a clean end. The owners go home on every path.
    fn decode_over_graphs(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<ServeOutcome, SpecError> {
        let (key, seed) = (self.graph_key, self.dev.digest());
        let owners = self.owners.take().ok_or(Error::IdentityMismatch)?;
        let (mut graphs, armed) = self.graphs.begin((&key, seed), owners)?;
        if let Armed::Recorded(why) = armed {
            self.clock.advance_ms(self.record_ms);
            self.dev.log(format!("graphs recorded: {why:?}"));
        } else {
            self.dev.log("graphs reused");
        }
        let served = graphs.replay(&key, seed).map_err(SpecError::from).and_then(|()| {
            let outcome = self.serve_rounds(request, emit, cancel)?;
            self.last_window = Some(graphs.run_rounds(outcome.rounds));
            Ok(outcome)
        });
        match &served {
            Ok(_) => self.graphs.end(&key, graphs, &mut self.owners),
            Err(_) => self.graphs.abandon(graphs, &mut self.owners),
        }
        served
    }

    fn prefix_resume(&mut self, request: &ServeRequest) -> Option<usize> {
        let prefix = self.prefix.as_mut()?;
        match prefix.begin(&mut self.dev, &request.prompt) {
            Ok(Some(start)) => {
                self.reused = start.resume;
                Some(start.resume)
            }
            Ok(None) => None,
            Err(_) => {
                prefix.invalidate();
                None
            }
        }
    }
}

impl RequestOwners for FakeStack {
    fn is_fresh(&self) -> bool {
        self.dev.position() == 0
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.dev.reset();
        Ok(())
    }

    fn resume(&mut self, request: &ServeRequest) -> Option<usize> {
        self.reused = 0;
        self.dev.log("resume");
        self.prefix_resume(request)
    }

    fn prefill(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), SpecError> {
        let started = self.clock.now();
        self.timing = (0.0, 0.0);
        self.dev.begin_request();
        self.dev.log(format!("prefill resume={resume}"));
        let result = self.read_prompt(request, resume, cancel);
        self.timing.0 = self.clock.since(started).as_secs_f64() * 1e3;
        result
    }

    fn decode(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<ServeOutcome, SpecError> {
        let started = self.clock.now();
        let result = self.decode_over_graphs(request, emit, cancel);
        self.timing.1 = self.clock.since(started).as_secs_f64() * 1e3;
        result
    }

    fn finish(&mut self, ended: Result<(), ServeError>) {
        let completed = matches!(ended, Ok(()) | Err(ServeError::Cancelled));
        self.dev.log(format!("finish completed={completed}"));
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.finish(completed);
        }
    }
}

impl ServeDevice for FakeStack {
    fn serve<E, C>(&mut self, request: &ServeRequest, emit: &mut E, cancel: &mut C) -> Result<ServeOutcome, ServeError>
    where
        E: FnMut(&[i32]) -> Result<(), Error>,
        C: FnMut() -> bool,
    {
        let max_context = self.max_context;
        run_request(self, request, max_context, emit, cancel)
    }

    fn reused_tokens(&self) -> usize {
        self.reused
    }

    fn last_timing(&self) -> (f64, f64) {
        self.timing
    }

    fn expert_tier_stats(&self) -> Option<original_serve_residency::ResidencyStats> {
        None
    }
}
