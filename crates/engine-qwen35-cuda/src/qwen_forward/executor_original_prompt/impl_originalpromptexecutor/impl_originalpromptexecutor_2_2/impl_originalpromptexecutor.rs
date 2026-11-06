//! Moved out of the parent module by STRA-338: impl OriginalPromptExecutor.

#[allow(unused_imports)]
use super::*;

#[path = "impl_originalpromptexecutor/forward_draft.rs"]
mod forward_draft;
#[path = "impl_originalpromptexecutor/forward_final.rs"]
mod forward_final;
#[path = "impl_originalpromptexecutor/forward_input.rs"]
mod forward_input;
#[path = "impl_originalpromptexecutor/forward_layers.rs"]
mod forward_layers;

/// The draft session, its embedding and the scalar policy that record the draft KV of a chunk.
type DraftArgs<'a, 'ctx> =
    (&'a mut OriginalDraftSession<'ctx>, &'a OriginalPromptEmbedding<'ctx>, &'a OriginalMtpScalarPolicy);

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// No target position is advanced here. Every read is actual GR arithmetic;
    /// recurrent/KV/PLE seals belong to the same still-private source transaction.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn forward<'session, 'program, 'loan>(
        &'program mut self,
        binding: &'program ModelBinding,
        dense: &'program DenseWeightCache<'ctx>,
        session: &'session mut QwenSession<'ctx>,
        source: &std::rc::Rc<OriginalPromptInput>,
        count: usize,
        kar: Option<&mut KarPleCache<'ctx>>,
        moe: &mut MoeWeightCache<'ctx>,
        arena: &mut OriginalPrefillArena<'loan, 'ctx>,
        draft: &'program mut OriginalDraftSession<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        policy: &OriginalMtpScalarPolicy,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<OriginalPromptPending<'session, 'program, 'ctx>> {
        let (tokens, first_position) = self.admit_window(binding, dense, session, source, count, arena.capacity())?;
        let _launch_sync = leleka_cuda_driver::PromptSyncTrace::enter();
        if tokens.is_empty() || tokens.len() > self.capacity || arena.capacity() != self.capacity {
            return Err(Error::InvalidDimension);
        }
        let checkpoint = session.original_checkpoint(binding)?;
        let draft_checkpoint = draft.checkpoint(binding, session)?;
        let mut txn = OriginalPromptTxn::begin(session, binding, source, count)?;
        let operation = self.forward_operation(
            binding,
            dense,
            &mut txn,
            (tokens, first_position),
            source,
            kar,
            moe,
            arena,
            (&mut *draft, embedding, policy),
            &mut cancelled,
        );
        self.finish_forward(operation, binding, dense, txn, moe, (draft, checkpoint, draft_checkpoint))
    }

    /// The prompt window of the chunk and its first position, after the executor accepted the session.
    fn admit_window<'src>(
        &self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &mut QwenSession<'ctx>,
        source: &'src std::rc::Rc<OriginalPromptInput>,
        count: usize,
        arena_capacity: usize,
    ) -> Result<(&'src [TokenId], u64)> {
        self.validate(binding, dense, session)?;
        let first_position = session.target_origin()?.next_position();
        let tokens = source.window(binding, first_position, count)?;
        crate::bringup_trace!(
            "DBG[{:.0}s] forward: tokens={} self.capacity={} arena.capacity={arena_capacity} count={count}",
            crate::qwen_forward::original_serve_stack::dbg_el(),
            tokens.len(),
            self.capacity
        );
        Ok((tokens, first_position))
    }

    /// An error rolls the transaction and the draft back; success leaves the pending target for the publisher.
    fn finish_forward<'session, 'program>(
        &'program mut self,
        operation: Result<(PromptDeviceFinal, OriginalPromptSample, OriginalDraftKvPending)>,
        binding: &'program ModelBinding,
        dense: &'program DenseWeightCache<'ctx>,
        txn: OriginalPromptTxn<'session, 'ctx>,
        moe: &mut MoeWeightCache<'ctx>,
        (draft, checkpoint, draft_checkpoint): (
            &'program mut OriginalDraftSession<'ctx>,
            OriginalSessionCheckpoint<'ctx>,
            OriginalDraftCheckpoint,
        ),
    ) -> Result<OriginalPromptPending<'session, 'program, 'ctx>> {
        match operation {
            Err(primary) => {
                self.forward_failed(binding, dense, txn, moe, (&checkpoint, draft, &draft_checkpoint), &primary);
                Err(primary)
            }
            Ok((completed, sample, draft_kv)) => Ok(OriginalPromptPending {
                txn: Some(txn),
                binding,
                dense,
                layers: &mut self.layers,
                failed: &mut self.failed,
                checkpoint,
                completed,
                sample,
                draft_kv,
                draft,
                draft_checkpoint,
            }),
        }
    }

    /// The whole fallible part of one chunk: input staging, row initialization, every layer, the final row and
    /// the draft KV. Its error is rolled back by `forward`.
    #[allow(clippy::too_many_arguments)]
    fn forward_operation<'program, 'loan>(
        &mut self,
        binding: &'program ModelBinding,
        dense: &'program DenseWeightCache<'ctx>,
        txn: &mut OriginalPromptTxn<'_, 'ctx>,
        (tokens, first_position): (&[TokenId], u64),
        source: &std::rc::Rc<OriginalPromptInput>,
        mut kar: Option<&mut KarPleCache<'ctx>>,
        moe: &mut MoeWeightCache<'ctx>,
        arena: &mut OriginalPrefillArena<'loan, 'ctx>,
        draft_args: DraftArgs<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(PromptDeviceFinal, OriginalPromptSample, OriginalDraftKvPending)> {
        // The last prompt seed belongs to Original Verifier. Every row
        // admitted here must have its authentic next token in the source.
        txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        let (staged_input, staged_ple, first_predecessors) = Self::stage_prompt_inputs(binding, txn, tokens, &mut kar)?;
        let rows = self.initialize_prompt_rows(
            binding,
            dense,
            txn,
            tokens,
            &mut kar,
            arena,
            (staged_input.as_ref(), staged_ple),
        )?;
        self.read_ahead_next_chunk(binding, source, (tokens, first_position), &mut kar, first_predecessors);
        let carrier = self.run_layers(binding, dense, moe, txn, Carrier::Plain(rows))?;
        let (mut rows, final_row, sample) = self.prepare_final_row(binding, dense, moe, txn, carrier)?;
        let draft_kv =
            self.record_draft_kv(binding, dense, moe, txn, (&mut rows, &final_row, &sample), draft_args, cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Session));
        }
        let _span = prof::span(PStage::FinishPreview, Some(self.context as &dyn prof::Drain));
        rows.finish_after_preview(binding, dense, txn, &final_row).map_err(|e| {
            crate::bringup_trace!(
                "DBG[{:.0}s] finish_after_preview err {e:?}",
                crate::qwen_forward::original_serve_stack::dbg_el()
            );
            e
        })?;
        Ok((final_row, sample, draft_kv))
    }

    /// Roll back after a failed chunk: stop the expert stream, then abort the transaction and the draft.
    fn forward_failed(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        txn: OriginalPromptTxn<'_, 'ctx>,
        moe: &mut MoeWeightCache<'ctx>,
        (checkpoint, draft, draft_checkpoint): (
            &OriginalSessionCheckpoint<'ctx>,
            &mut OriginalDraftSession<'ctx>,
            &OriginalDraftCheckpoint,
        ),
        primary: &Error,
    ) {
        crate::bringup_trace!(
            "DBG[{:.0}s] forward operation failed: {primary:?}",
            crate::qwen_forward::original_serve_stack::dbg_el()
        );
        // stop the chunk's expert stream before the transaction rolls back
        if moe.end_prompt_stream().is_err() {
            self.failed = true;
        }
        let cleanup = txn.abort_with_draft(binding, dense, &mut self.layers, checkpoint, draft, draft_checkpoint);
        if cleanup.is_err() || self.context.is_poisoned() {
            self.failed = true;
        }
    }
}
