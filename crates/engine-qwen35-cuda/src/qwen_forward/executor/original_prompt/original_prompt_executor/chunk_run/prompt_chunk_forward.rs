//! `OriginalPromptExecutor::forward`: one batched prompt chunk, from input staging through every layer to the final
//! row, its sample and the draft KV. An error rolls the transaction and the draft back; success leaves a pending
//! target to publish.

use super::{
    BoundLayerKind, Carrier, ChunkCaches, ChunkDraft, ChunkInFlight, ChunkRollback, ChunkWork, Context,
    DenseWeightCache, Error, InputStage, KarPleCache, ModelBinding, MoeWeightCache, OpenChunk, OriginalDraftKvPending,
    OriginalMtpPrefill, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalPrefillArena,
    OriginalPromptDevice, OriginalPromptDraftOutcome, OriginalPromptEmbedding, OriginalPromptExecutor,
    OriginalPromptPending, OriginalPromptSample, OriginalPromptTxn, PStage, PromptChunkSource, PromptChunkTarget,
    PromptDeviceFinal, PromptDeviceNormedRows, PromptDeviceRows, PromptDeviceSource, PromptInputStage, PromptWeights,
    QsaLayerDevices, QwenSession, Result, RetainedOriginalMtpWeights, RowsUpload, Stage, StagedInput, TokenId,
    driver_error, prof,
};
use crate::qwen_forward::session::original_prompt::DraftRollback;

mod forward_draft;
mod forward_final;
mod forward_input;
mod forward_layers;
use forward_draft::DraftKvInputs;
use forward_input::StagedChunkInput;

/// What a completed chunk leaves for the publisher: the final row, its sample and the draft KV.
type ForwardDone = (PromptDeviceFinal, OriginalPromptSample, OriginalDraftKvPending);

/// The initialized rows of a chunk, the two tokens before it and the staged host input that must outlive the chunk.
type StagedRows<'arena, 'loan, 'ctx> =
    (PromptDeviceRows<'static, 'arena, 'loan, 'ctx>, Option<[i32; 2]>, Option<StagedInput>);

/// A bring-up trace line for one step of the chunk.
fn trace_step(step: &str) {
    crate::bringup_trace!("DBG[{:.0}s] {step}", crate::qwen_forward::original_serve_stack::dbg_el());
}

/// Whether a chunk of `rows` rows runs in an arena of `arena_capacity` rows on an executor sized for
/// `executor_capacity` rows. The executor's own buffers are sized for its capacity; an arena up to that size serves
/// the chunk (the prompt loan ladder lends a smaller arena to a smaller chunk). An arena that cannot hold the rows
/// or that exceeds the executor's capacity is refused.
fn arena_serves_chunk(rows: usize, arena_capacity: usize, executor_capacity: usize) -> bool {
    rows != 0 && rows <= arena_capacity && arena_capacity <= executor_capacity
}

/// Traces a failing step of the chunk and passes the error on.
fn trace_error(step: &str, error: Error) -> Error {
    crate::bringup_trace!("DBG[{:.0}s] {step} err {error:?}", crate::qwen_forward::original_serve_stack::dbg_el());
    error
}

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// No target position is advanced here. Every read is actual GR arithmetic;
    /// recurrent/KV/PLE seals belong to the same still-private source transaction.
    pub(in crate::qwen_forward) fn forward<'session, 'program, 'loan>(
        &'program mut self,
        target: PromptChunkTarget<'session, 'program, 'ctx>,
        caches: ChunkCaches<'_, 'loan, 'ctx>,
        mut draft: ChunkDraft<'program, 'ctx>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<OriginalPromptPending<'session, 'program, 'ctx>> {
        let PromptChunkTarget { weights, session, tokens: chunk_source } = target;
        let binding = weights.binding;
        let ChunkCaches { kar, moe, arena } = caches;
        let (window, first_position) = self.admit_window(weights, session, chunk_source, arena.capacity())?;
        let _launch_sync = leleka_cuda_driver::PromptSyncTrace::enter();
        if !self.arena_holds_window(window.len(), arena.capacity()) {
            return Err(Error::InvalidDimension);
        }
        let checkpoint = session.original_checkpoint(binding)?;
        let draft_checkpoint = draft.session.checkpoint(binding, session)?;
        let PromptChunkSource { source, count } = chunk_source;
        let mut txn = OriginalPromptTxn::begin(session, binding, source, count)?;
        let chunk = ChunkInFlight { weights, txn: &mut txn, window, first_position, source };
        let caches = ChunkCaches { kar, moe: &mut *moe, arena };
        let operation = self.forward_operation(chunk, caches, draft.reborrow(), &mut cancelled);
        let rollback = ChunkRollback { draft: draft.session, checkpoint, draft_checkpoint };
        self.finish_forward(operation, weights, OpenChunk { txn, moe }, rollback)
    }

    /// Whether a chunk of `rows` rows runs in an arena of `arena_capacity` rows (see `arena_serves_chunk`).
    fn arena_holds_window(&self, rows: usize, arena_capacity: usize) -> bool {
        arena_serves_chunk(rows, arena_capacity, self.capacity)
    }

    /// The prompt window of the chunk and its first position, after the executor accepted the session.
    fn admit_window<'src>(
        &self,
        weights: PromptWeights<'_, 'ctx>,
        session: &mut QwenSession<'ctx>,
        chunk_source: PromptChunkSource<'src>,
        arena_capacity: usize,
    ) -> Result<(&'src [TokenId], u64)> {
        let PromptChunkSource { source, count } = chunk_source;
        self.validate(weights.binding, weights.dense, session)?;
        let first_position = session.target_origin()?.next_position();
        let tokens = source.window(weights.binding, first_position, count)?;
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
        operation: Result<ForwardDone>,
        weights: PromptWeights<'program, 'ctx>,
        open: OpenChunk<'session, '_, 'ctx>,
        mut rollback: ChunkRollback<'program, 'ctx>,
    ) -> Result<OriginalPromptPending<'session, 'program, 'ctx>> {
        match operation {
            Err(primary) => {
                self.forward_failed(weights, open, &mut rollback, &primary);
                Err(primary)
            }
            Ok((completed, sample, draft_kv)) => {
                let ChunkRollback { draft, checkpoint, draft_checkpoint } = rollback;
                Ok(OriginalPromptPending {
                    txn: Some(open.txn),
                    binding: weights.binding,
                    dense: weights.dense,
                    layers: &mut self.layers,
                    failed: &mut self.failed,
                    checkpoint,
                    completed,
                    sample,
                    draft_kv,
                    draft,
                    draft_checkpoint,
                })
            }
        }
    }

    /// The whole fallible part of one chunk: input staging, row initialization, every layer, the final row and
    /// the draft KV. Its error is rolled back by `forward`.
    fn forward_operation<'loan>(
        &mut self,
        mut chunk: ChunkInFlight<'_, '_, 'ctx>,
        caches: ChunkCaches<'_, 'loan, 'ctx>,
        draft: ChunkDraft<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ForwardDone> {
        // The last prompt seed belongs to Original Verifier. Every row
        // admitted here must have its authentic next token in the source.
        chunk.txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
        let ChunkCaches { mut kar, moe, arena } = caches;
        let staged = self.stage_prompt_rows(&mut chunk, &mut kar, arena);
        let (rows, first_predecessors, _staged) = staged.map_err(|error| trace_error("stage_prompt_rows", error))?;
        self.read_ahead_next_chunk(&chunk, &mut kar, first_predecessors);
        let mut work = ChunkWork { weights: chunk.weights, moe, txn: &*chunk.txn };
        let layers = self.run_layers(&mut work, Carrier::Plain(rows));
        let carrier = layers.map_err(|error| trace_error("run_layers", error))?;
        let finished = self.finish_chunk_rows(work, carrier, draft, cancelled);
        finished.map_err(|error| trace_error("finish_chunk_rows", error))
    }

    /// Stages the inputs of the chunk and initializes its rows on the device; the staged host input is returned
    /// because the chunk keeps it until the end.
    fn stage_prompt_rows<'arena, 'loan>(
        &mut self,
        chunk: &mut ChunkInFlight<'_, '_, 'ctx>,
        kar: &mut Option<&mut KarPleCache<'ctx>>,
        arena: &'arena mut OriginalPrefillArena<'loan, 'ctx>,
    ) -> Result<StagedRows<'arena, 'loan, 'ctx>> {
        let binding = chunk.weights.binding;
        let (staged_input, staged_ple, first_predecessors) =
            Self::stage_prompt_inputs(binding, &mut *chunk.txn, chunk.window, kar)
                .map_err(|error| trace_error("stage_prompt_inputs", error))?;
        let staged = StagedChunkInput { input: staged_input.as_ref(), ple: staged_ple };
        let rows = self
            .initialize_prompt_rows(chunk, kar, arena, staged)
            .map_err(|error| trace_error("initialize_prompt_rows", error))?;
        Ok((rows, first_predecessors, staged_input))
    }

    /// The final row of the last layer, its sample, the draft KV and the end of the preview.
    fn finish_chunk_rows(
        &mut self,
        mut work: ChunkWork<'_, '_, 'ctx>,
        carrier: Carrier<'_, '_, '_, 'ctx>,
        draft: ChunkDraft<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ForwardDone> {
        let (mut rows, final_row, sample) = self.prepare_final_row(&mut work, carrier)?;
        let inputs = DraftKvInputs {
            weights: work.weights,
            moe: &*work.moe,
            txn: work.txn,
            final_row: &final_row,
            sample: &sample,
            context: self.context,
        };
        let draft_kv = self.record_draft_kv(inputs, &mut rows, draft, cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Session));
        }
        let _span = prof::span(PStage::FinishPreview, Some(self.context));
        rows.finish_after_preview(work.weights.binding, work.weights.dense, work.txn, &final_row)
            .map_err(|error| trace_error("finish_after_preview", error))?;
        Ok((final_row, sample, draft_kv))
    }

    /// Roll back after a failed chunk: stop the expert stream, then abort the transaction and the draft.
    fn forward_failed(
        &mut self,
        weights: PromptWeights<'_, 'ctx>,
        open: OpenChunk<'_, '_, 'ctx>,
        rollback: &mut ChunkRollback<'_, 'ctx>,
        primary: &Error,
    ) {
        let OpenChunk { txn, moe } = open;
        crate::bringup_trace!(
            "DBG[{:.0}s] forward operation failed: {primary:?}",
            crate::qwen_forward::original_serve_stack::dbg_el()
        );
        // stop the chunk's expert stream before the transaction rolls back
        if moe.end_prompt_stream().is_err() {
            self.failed = true;
        }
        let ChunkRollback { draft, checkpoint, draft_checkpoint } = rollback;
        let rollback = DraftRollback { draft, prior: draft_checkpoint };
        let cleanup = txn.abort_with_draft(weights, &mut self.layers, checkpoint, rollback);
        if cleanup.is_err() || self.context.is_poisoned() {
            self.failed = true;
        }
    }
}

#[cfg(test)]
mod arena_tests {
    use super::arena_serves_chunk;

    #[test]
    fn a_smaller_arena_serves_a_chunk_that_fits_it() {
        assert!(arena_serves_chunk(1815, 2048, 8192));
        assert!(arena_serves_chunk(512, 512, 8192));
        assert!(arena_serves_chunk(8192, 8192, 8192));
    }

    #[test]
    fn an_arena_that_cannot_hold_the_rows_or_exceeds_the_executor_is_refused() {
        assert!(!arena_serves_chunk(0, 2048, 8192));
        assert!(!arena_serves_chunk(513, 512, 8192));
        assert!(!arena_serves_chunk(100, 16384, 8192));
    }
}
