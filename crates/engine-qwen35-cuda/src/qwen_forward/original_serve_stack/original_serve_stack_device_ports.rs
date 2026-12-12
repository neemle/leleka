//! The ports OriginalServeStack implements for its callers: the prefix cache's device side (`PrefixDevice`), the
//! request flow (`RequestOwners`) and the serve device (`ServeDevice`), plus lent-slot refill and tier reports.

use super::{
    Clock, Error, OriginalServeStack, PARKED_STATE_ESTIMATE, ParkedBlock, PrefixDevice,
    PromptWeights, RequestOwners, Result, ServeDevice, ServeError, ServeOutcome, ServeRequest, SpecError, StackBlock,
    StackState, operator_text, original_serve_residency, parked_bytes_per_token, profile,
};

/// The prefix cache's device side over the stack's own owners.
impl<'a, 'ctx> PrefixDevice for OriginalServeStack<'a, 'ctx> {
    type State = StackState;
    type Block = StackBlock;
    fn position(&self) -> Result<u64> {
        Ok(self.session.target_origin()?.next_position())
    }
    fn estimate(&self, block_tokens: usize) -> (usize, usize) {
        (PARKED_STATE_ESTIMATE, block_tokens * parked_bytes_per_token(self.binding.dims().qsa_layers()))
    }
    fn park_state(&mut self) -> Result<StackState> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let _p = profile::span("prefix.park_state");
        let session = self.executor.park_session(self.binding, &mut self.session)?;
        let draft = self.draft.checkpoint(self.binding, &self.session)?;
        Ok(StackState { session, draft })
    }
    fn park_block(&mut self, first: usize, tokens: usize) -> Result<StackBlock> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let _p = profile::span("prefix.park_block");
        self.executor.park_block(&self.session, first, tokens).map(StackBlock)
    }
    fn park_tail(&mut self, first: usize, tokens: usize) -> Result<StackBlock> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let _p = profile::span("prefix.park_tail");
        self.executor.park_block(&self.session, first, tokens).map(StackBlock)
    }
    fn import(&mut self, state: &StackState, blocks: &[(usize, &StackBlock)]) -> Result<()> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let blocks: Vec<&ParkedBlock> = blocks.iter().map(|(_, block)| &block.0).collect();
        let _p = profile::span("prefix.import_session");
        // a refused import touches nothing; a failed physical one poisons the executor
        let weights = PromptWeights::new(self.binding, &self.dense);
        let imported = self.executor.import_session(weights, &mut self.session, &state.session, &blocks);
        if let Err(error) = imported {
            self.mark_broken(error);
        }
        imported
    }
    fn restore_draft(&mut self, state: &StackState, resume: usize) -> Result<()> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let result = (|| {
            {
                let _p = profile::span("prefix.draft_resume_at");
                self.draft.resume_at(self.binding, &self.dense, &self.session, &state.draft)?;
            }
            let upto = i64::try_from(resume).map_err(|_| Error::Overflow)?;
            let _p = profile::span("prefix.mtp_kv_restore");
            self.executor.mtp_kv_restore(self.binding, &self.session, &mut self.draft, upto)
        })();
        if let Err(error) = result {
            self.mark_broken(error);
        }
        result
    }
    fn available_memory(&self) -> Option<u64> {
        crate::conversation::memory::available_memory(&self.config.memory)
    }
}

impl<'a, 'ctx> RequestOwners for OriginalServeStack<'a, 'ctx> {
    fn is_fresh(&self) -> bool {
        self.state.broken.is_none()
            && self.session.original_state_lag().is_none()
            && self.session.target_origin().is_ok_and(|origin| origin.next_position() == 0)
    }
    fn reset(&mut self) -> std::result::Result<(), Error> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let _p = profile::span("request.reset");
        let result = (|| {
            let empty = self.empty_session.rebased_empty(&self.session)?;
            self.executor.restore_session(self.binding, &self.dense, &mut self.session, &empty)?;
            self.draft.reset_to_empty(self.binding, &self.dense, &self.session, &self.empty_draft)
        })();
        if let Err(error) = result {
            self.mark_broken(error);
        }
        result
    }
    fn resume(&mut self, request: &ServeRequest) -> Option<usize> {
        self.state.reused = 0;
        self.state.resume_point = 0;
        if self.prefix.is_some() {
            return self.prefix_resume(request);
        }
        let mut conversation = self.conversation.take()?;
        let _resume_span = profile::span("request.resume");
        let resume = if self.state.broken.is_some() {
            conversation.invalidate();
            None
        } else {
            match conversation.begin(self, &request.prompt) {
                Ok(start) => {
                    self.state.reused = start.read_from;
                    self.state.resume_point = start.resume;
                    Some(start.resume)
                }
                Err(error) => {
                    // the cache is an optimisation: drop it and start from the empty prompt (`reset`)
                    operator_text(&format!("conversation cache: {error}; reading the whole prompt"));
                    conversation.invalidate();
                    None
                }
            }
        };
        self.conversation = Some(conversation);
        resume
    }
    fn prefill(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let started = self.config.clock.now();
        self.state.timing = (0.0, 0.0);
        self.state.marks.resumed = self.state.marks.since(&self.config.clock);
        let result = self.prefill_phase(request, resume, cancel);
        if matches!(result, Err(SpecError::Cancelled)) {
            self.keep_conversation_after_cancelled_prefill(request);
        }
        self.state.marks.prefilled = self.state.marks.since(&self.config.clock);
        self.state.timing.0 = self.config.clock.since(started).as_secs_f64() * 1e3;
        result
    }
    fn decode(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<()>,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let started = self.config.clock.now();
        let tier0 = self.tier.residency.stats;
        let result = self.decode_phase(request, emit, cancel);
        match (result.is_ok(), self.state.tail_consumed.take()) {
            (true, Some(consumed)) if self.state.broken.is_none() => self.prefix_after_decode(&consumed),
            _ => {}
        }
        self.settle_lent_refills();
        self.state.timing.1 = self.config.clock.since(started).as_secs_f64() * 1e3;
        profile::add("decode.phase", self.state.timing.1);
        self.report_tier_request(tier0);
        self.report_request_profile();
        result
    }
    fn finish(&mut self, ended: std::result::Result<(), ServeError>) {
        let completed = self.state.broken.is_none() && matches!(ended, Ok(()) | Err(ServeError::Cancelled));
        if let Some(conversation) = self.conversation.as_mut() {
            conversation.finish(completed);
        }
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.finish(completed);
            let (admitted, park_ms, consider_ms) = prefix.request_parking();
            operator_text(&format!(
                "prefix request done: admitted={admitted} park_ms={park_ms:.1} policy_ms={consider_ms:.1} {}",
                prefix.describe()
            ));
        }
    }
}

/// The request layer's view of the stack: the inherent methods, called once per request.
impl<'a, 'ctx> ServeDevice for OriginalServeStack<'a, 'ctx> {
    fn serve<E, C>(
        &mut self,
        request: &ServeRequest,
        emit: &mut E,
        cancel: &mut C,
    ) -> std::result::Result<ServeOutcome, ServeError>
    where
        E: FnMut(&[i32]) -> Result<()>,
        C: FnMut() -> bool,
    {
        OriginalServeStack::serve(self, request, emit, cancel)
    }
    fn reused_tokens(&self) -> usize {
        OriginalServeStack::reused_tokens(self)
    }
    fn last_timing(&self) -> (f64, f64) {
        OriginalServeStack::last_timing(self)
    }
    fn expert_tier_stats(&self) -> Option<original_serve_residency::ResidencyStats> {
        OriginalServeStack::expert_tier_stats(self)
    }
}

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// An exit before the decode phase queued the refill still refills now; one before it waited still waits.
    fn settle_lent_refills(&mut self) {
        if std::mem::take(&mut self.state.refill_due) {
            if let Some(cache) = self.expert_cache.as_mut() {
                if let Err(error) = original_serve_residency::refill_lent(
                    self.binding,
                    &self.moe,
                    cache,
                    &mut self.tier.residency.spans,
                    false,
                ) {
                    self.mark_broken(error);
                }
            }
        }
        if std::mem::take(&mut self.state.refill_pending) {
            if let Some(cache) = self.expert_cache.as_mut() {
                if let Err(error) = original_serve_residency::settle_refill(cache) {
                    self.mark_broken(error);
                }
            }
        }
    }
    fn report_tier_request(&self, tier0: original_serve_residency::ResidencyStats) {
        if profile::enabled() {
            let t1 = self.tier.residency.stats;
            let (v, p, c) = (
                t1.vram_entries - tier0.vram_entries,
                t1.pcie_entries - tier0.pcie_entries,
                t1.cpu_entries - tier0.cpu_entries,
            );
            let all = (v + p + c).max(1) as f64;
            // the Original's hit rate: VRAM entries over VRAM + CPU entries (PCIe entries are in neither count)
            eprintln!(
                "DBG tier request: vram {v} ({:.1}%) pcie {p} ({:.1}%) cpu {c} ({:.1}%) \
                 hit_rate_original_def {:.1}% adaptations {} swaps {} pcie_num {}",
                100.0 * v as f64 / all,
                100.0 * p as f64 / all,
                100.0 * c as f64 / all,
                100.0 * v as f64 / ((v + c).max(1) as f64),
                t1.adaptations - tier0.adaptations,
                t1.swaps - tier0.swaps,
                self.pcie_num_for_report()
            );
        }
    }
    fn pcie_num_for_report(&self) -> u32 {
        self.tier
            .residency
            .strata_pcie_auto
            .as_ref()
            .map(|s| s.pcie_num())
            .or_else(|| self.tier.residency.pcie_lag.as_ref().map(|l| l.pcie_num()))
            .or_else(|| self.tier.residency.pcie_auto.as_ref().map(|a| a.pcie_num()))
            .unwrap_or(self.config.expert_tier.pcie_num())
    }
    fn report_request_profile(&mut self) {
        // graphs captured after the window/commit graphs: the MTP round programs of this request's drafts
        let (capture_ms, instantiate_ms, _) = leleka_cuda_driver::original_capture_timing::take();
        profile::add("mtp.capture", capture_ms);
        profile::add("mtp.instantiate", instantiate_ms);
        profile::add("prefill.phase", self.state.timing.0);
        profile::report("request");
        self.tier.residency.flush_routing();
        self.seed_coverage_trace();
    }
}
