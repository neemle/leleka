//! One published prompt chunk of OriginalServeStack (with or without a loan of the expert cache's last slots) and
//! the prefix and conversation checkpoints taken after a chunk, at the end of prefill and of decode, or on a cancel.

use super::{
    ChunkOutcome, Error, OriginalExpertCache, OriginalPrefillArena, OriginalPromptInput, OriginalServeStack,
    PrefixServe, PromptChunk, Rc, ResumeDevice, ServeRequest, SpecError, StackBlock, StackState, TierState,
    operator_text, profile, tier_for,
};

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// One batched chunk of `count` rows from the session's position: the forward transaction and its publication.
    /// With a loan the chunk's buffers are the expert cache's last slots, lent for this chunk only (the lent
    /// slots stay misses until `prefill_phase` refills them); otherwise the stack's own buffers.
    pub(in super::super) fn prefill_chunk(
        &mut self,
        source: &Rc<OriginalPromptInput>,
        count: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let mut chunk = PromptChunk {
            binding: self.binding,
            executor: &mut self.executor,
            dense: &self.dense,
            session: &mut self.session,
            source,
            kar: self.kar.as_mut(),
            moe: &mut self.moe,
            draft: &mut self.draft,
            embedding: &self.embedding,
            scalar_policy: &self.policy.scalar_policy,
        };
        let first = chunk.session.target_origin().map(|o| o.next_position()).unwrap_or(0);
        super::super::super::prefill_profile::begin_chunk();
        let ran = match (self.tier.loan, self.expert_cache.as_mut(), self.arena.as_mut()) {
            (Some(slots), Some(cache), _) => match lend_tail(cache, &self.tier, slots, count) {
                Ok(mut lent) => chunk.run(count, &mut lent, cancel),
                Err(e) => Err(SpecError::Forward(super::super::super::original_serve_verifier::driver_error(&e))),
            },
            (_, _, Some(own)) => chunk.run(count, own, cancel),
            _ => Err(Error::IdentityMismatch.into()),
        };
        ran.inspect(|()| super::super::super::prefill_profile::end_chunk(first, count))
    }

    /// The prefix cache at the end of the prefill: with `TailMode::Prompt` or `Reply` a checkpoint at `n - 1`, where
    /// the next turn of the session resumes (its prompt starts with this one). A checkpoint that cannot be taken
    /// costs only itself.
    pub(in super::super) fn prefix_after_prefill(&mut self, prompt: &[i32]) {
        let Some(mut prefix) = self.prefix.take() else { return };
        let _span = profile::span("prefix.after_prefill");
        match prefix.after_prefill(self, prompt) {
            Ok(ChunkOutcome::Admitted { tokens, new_blocks, bytes, park_ms }) => {
                operator_text(&format!(
                    "prefix tail admit (prompt end): tokens={tokens} new_blocks={new_blocks} mib={} \
                     park_ms={park_ms:.1}",
                    bytes >> 20
                ));
            }
            Ok(other) => operator_text(&format!(
                "prefix tail (prompt end) not taken: {other:?}: {}",
                prefix.take_note().unwrap_or_default()
            )),
            Err(error) => {
                operator_text(&format!("prefix cache: {error:?} while checkpointing the end of the prefill; skipped"))
            }
        }
        self.prefix = Some(prefix);
    }

    /// The end of the decode (`TailMode::Reply`): a checkpoint at the end of the prompt and the committed reply. The
    /// session is settled and the draft ring stands at its position (`decode_phase` made sure); the cells past the
    /// prompt were produced by the decode.
    pub(in super::super) fn prefix_after_decode(&mut self, consumed: &[i32]) {
        let Some(mut prefix) = self.prefix.take() else { return };
        let _span = profile::span("prefix.after_decode");
        let taken = prefix.after_decode(self, consumed);
        report_decode_tail(&mut prefix, taken.map(Some), "decode end");
        self.prefix = Some(prefix);
    }

    /// After the response of a request was published (`LELEKA_PREFIX_PARK_ASYNC`): the end-of-decode checkpoint the
    /// request deferred, taken before the next request can start. Nothing ran on the device since the decode ended,
    /// so the parked bytes are those `prefix_after_decode` would have taken. Its profile sections are reported on
    /// their own line, `park_deferred`.
    ///
    /// Returns whether a checkpoint was deferred and attempted (the prefix summary has changed).
    pub(crate) fn prefix_after_response(&mut self) -> bool {
        if self.state.broken.is_some() || !self.prefix.as_ref().is_some_and(PrefixServe::has_deferred_tail) {
            return false;
        }
        let Some(mut prefix) = self.prefix.take() else { return false };
        {
            let _span = profile::span("prefix.after_response");
            let taken = prefix.after_response(self);
            report_decode_tail(&mut prefix, taken, "decode end, after the response");
        }
        self.prefix = Some(prefix);
        self.note_memory();
        profile::report("park_deferred");
        true
    }

    /// The prefix cache after a published chunk: a checkpoint at the grid point if the policy wants one. A checkpoint
    /// that cannot be built costs the cache, never the request.
    pub(in super::super) fn prefix_after_chunk(&mut self, prompt: &[i32], end: usize) {
        let Some(mut prefix) = self.prefix.take() else { return };
        let _span = profile::span("prefix.after_chunk");
        match prefix.after_chunk(self, prompt, end) {
            Ok(ChunkOutcome::Admitted { tokens, new_blocks, bytes, park_ms }) => {
                if crate::settings::process().diagnostics.prefix_trace {
                    operator_text(&format!(
                        "prefix admit: tokens={tokens} new_blocks={new_blocks} mib={} park_ms={park_ms:.1}",
                        bytes >> 20
                    ));
                }
            }
            Ok(other) => {
                if crate::settings::process().diagnostics.prefix_trace && !matches!(other, ChunkOutcome::Nothing) {
                    operator_text(&format!(
                        "prefix admit (grid point {end}) not taken: {other:?}: {}",
                        prefix.take_note().unwrap_or_default()
                    ));
                }
            }
            Err(error) => {
                operator_text(&format!("prefix cache: {error:?} while checkpointing; dropping the cache"));
                prefix.invalidate();
            }
        }
        self.prefix = Some(prefix);
    }

    /// A cancel between two prompt chunks leaves the session at the last published one: that is still the request's
    /// conversation (`ServeConversation::note_cancelled_prefill`). The claim needs the same state a live continuation
    /// needs at the next request: nothing lost, the recurrent state settled and the draft ring at the session's
    /// position.
    pub(in super::super) fn keep_conversation_after_cancelled_prefill(&mut self, request: &ServeRequest) {
        let Some(mut conversation) = self.conversation.take() else { return };
        if let Ok(position) = ResumeDevice::position(self) {
            let in_step = ResumeDevice::live_in_step(self);
            if conversation.note_cancelled_prefill(&request.prompt, position, in_step) {
                operator_text(&format!("cancelled request keeps its conversation: {position} tokens live"));
            }
        }
        self.conversation = Some(conversation);
    }

    /// The conversation cache's bookkeeping after a published chunk. A checkpoint that cannot be saved costs
    /// the cache, never the request: the cache is dropped and the request goes on.
    pub(in super::super) fn after_prompt_action(
        &mut self,
        prompt: &[i32],
        action: &crate::backend::original_prompt::PromptAction,
    ) {
        let Some(mut conversation) = self.conversation.take() else { return };
        let _span = profile::span("conv.after_action");
        if let Err(error) = conversation.after_action(self, prompt, action) {
            operator_text(&format!("conversation cache: {error}; dropping the cache"));
            conversation.invalidate();
        }
        self.conversation = Some(conversation);
    }
}

/// The operator line of an end-of-decode checkpoint attempt (`None`: nothing was deferred, nothing to say).
fn report_decode_tail(
    prefix: &mut PrefixServe<StackState, StackBlock>,
    taken: std::result::Result<Option<ChunkOutcome>, Error>,
    when: &str,
) {
    match taken {
        Ok(Some(ChunkOutcome::Admitted { tokens, new_blocks, bytes, park_ms })) => operator_text(&format!(
            "prefix tail admit ({when}): tokens={tokens} new_blocks={new_blocks} mib={} park_ms={park_ms:.1}",
            bytes >> 20
        )),
        Ok(None | Some(ChunkOutcome::Deferred)) => {}
        Ok(Some(other)) => operator_text(&format!(
            "prefix tail ({when}) not taken: {other:?}: {}",
            prefix.take_note().unwrap_or_default()
        )),
        Err(error) => operator_text(&format!("prefix cache: {error:?} while checkpointing the {when}; skipped")),
    }
}

/// The chunk's loan from the expert cache: the smallest rung of the ladder that holds `count` rows, else the full loan.
fn lend_tail<'l, 'ctx>(
    cache: &'l mut OriginalExpertCache<'ctx>,
    tier: &TierState,
    slots: usize,
    count: usize,
) -> std::result::Result<OriginalPrefillArena<'l, 'ctx>, leleka_cuda_driver::Error> {
    let _span = super::super::super::prefill_profile::span(super::super::super::prefill_profile::Stage::Lend, None);
    let (slots, options) = tier_for(&tier.loan_tiers, count).map_or((slots, tier.layout), |t| (t.slots, t.layout));
    cache.lend_prefill_tail(slots, options)
}
