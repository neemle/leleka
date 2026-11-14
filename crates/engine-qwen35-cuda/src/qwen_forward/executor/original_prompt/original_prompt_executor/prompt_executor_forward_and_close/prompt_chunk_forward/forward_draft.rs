//! STRA-338 size: the draft-KV phase of `OriginalPromptExecutor::forward`.

use super::{
    ChunkDraft, Context, Error, MoeWeightCache, OriginalDraftKvPending, OriginalMtpPrefill,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalPromptDraftOutcome, OriginalPromptEmbedding,
    OriginalPromptExecutor, OriginalPromptSample, OriginalPromptTxn, PStage, PromptDeviceFinal, PromptDeviceRows,
    PromptWeights, Result, RetainedOriginalMtpWeights, Stage, prof, trace_error, trace_step,
};
use crate::qwen_forward::prompt_device_rows::{
    DraftKvRequest, FinalPromptSources, ScalarDraftKvRequest, ScalarPromptSources,
};
use leleka_cuda_driver::{
    MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalMtpActor, RecordRun, ScalarDraftKvSources,
};

/// The read-only inputs both draft-KV producers (batched and scalar fallback) take from the chunk.
pub(super) struct DraftKvInputs<'a, 'ctx> {
    pub(super) weights: PromptWeights<'a, 'ctx>,
    pub(super) moe: &'a MoeWeightCache<'ctx>,
    pub(super) txn: &'a OriginalPromptTxn<'a, 'ctx>,
    pub(super) final_row: &'a PromptDeviceFinal,
    pub(super) sample: &'a OriginalPromptSample,
    pub(super) context: &'ctx Context<'ctx>,
}

/// The batched draft producer and the batch workspace it records through.
struct BatchedDraftDevice<'a, 'ctx> {
    producer: &'a mut OriginalMtpPrefill<'ctx>,
    workspace: &'a mut NativeBatchWorkspace<'ctx>,
}

/// The ring and its snapshot the draft KV is written into, and the first position that is still needed.
struct DraftRing<'a, 'ctx> {
    ring: &'a mut MtpOriginalInt8<'ctx>,
    prior: &'a MtpInt8Snapshot,
    first_needed: usize,
}

/// The scalar fallback's actor, retained scalar weights and retained MTP weights.
struct DraftScalarOwners<'a, 'ctx> {
    actor: &'a mut OriginalMtpActor<'ctx>,
    scalar_weights: std::rc::Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    retained_mtp: &'a RetainedOriginalMtpWeights<'ctx>,
}

/// The owners of the two producers: the batched one and the scalar fallback's.
struct DraftProducers<'a, 'ctx> {
    batched: &'a mut OriginalMtpPrefill<'ctx>,
    scalar: DraftScalarOwners<'a, 'ctx>,
}

/// The embedding, scalar policy and cancellation the producers share.
struct DraftExtras<'a, 'ctx, C> {
    embedding: &'a OriginalPromptEmbedding<'ctx>,
    policy: &'a OriginalMtpScalarPolicy,
    cancelled: &'a mut C,
}

/// What the scalar fallback needs when the batched producer falls back: its owners, the ring, the policy and the
/// cancellation poll.
struct ScalarFallback<'a, 'ctx, C> {
    owners: DraftScalarOwners<'a, 'ctx>,
    ring: DraftRing<'a, 'ctx>,
    policy: &'a OriginalMtpScalarPolicy,
    cancelled: &'a mut C,
}

fn outcome_name(outcome: &OriginalPromptDraftOutcome) -> &'static str {
    match outcome {
        OriginalPromptDraftOutcome::Completed(_) => "Completed",
        OriginalPromptDraftOutcome::Fallback(_) => "Fallback",
        OriginalPromptDraftOutcome::Skipped => "Skipped",
        OriginalPromptDraftOutcome::Cancelled => "Cancelled",
    }
}

fn trace_outcome(step: &str, outcome: &OriginalPromptDraftOutcome) {
    crate::bringup_trace!(
        "DBG[{:.0}s] {step} -> {}",
        crate::qwen_forward::original_serve_stack::dbg_el(),
        outcome_name(outcome)
    );
}

fn completed_draft(outcome: OriginalPromptDraftOutcome) -> Result<OriginalDraftKvPending> {
    match outcome {
        OriginalPromptDraftOutcome::Completed(completed) => Ok(completed),
        // Optional unported storage and actual no-materialization
        // need separate genuine outcomes; refusal advances neither.
        OriginalPromptDraftOutcome::Fallback(_)
        | OriginalPromptDraftOutcome::Skipped
        | OriginalPromptDraftOutcome::Cancelled => Err(Error::Unsupported(Stage::Session)),
    }
}

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// Records the draft KV of the chunk into the draft session's pending ring.
    pub(super) fn record_draft_kv(
        &mut self,
        inputs: DraftKvInputs<'_, 'ctx>,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        draft: ChunkDraft<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<OriginalDraftKvPending> {
        let draft_span = prof::span(PStage::DraftKv, Some(self.context as &dyn prof::Drain));
        let draft_kv = self.draft_kv_in_ring(inputs, rows, draft, cancelled)?;
        trace_step("forward: draft kv ok");
        drop(draft_span);
        Ok(draft_kv)
    }

    fn draft_kv_in_ring(
        &mut self,
        inputs: DraftKvInputs<'_, 'ctx>,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        draft: ChunkDraft<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<OriginalDraftKvPending> {
        let binding = inputs.weights.binding;
        let producer = self.mtp_prefill.as_mut().ok_or(Error::IdentityMismatch)?;
        // The scalar (short prompt) fallback must run on the drafter's OWN scalar owner: the ring of the shared
        // layout is paired with that owner's main arena, a standalone owner is refused with InvalidQwenShape.
        let (context, max_t) = (self.context, self.max_t);
        let actor = self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding, context, max_t)?;
        let scalar_weights = std::rc::Rc::clone(self.mtp_scalar_weights.as_ref().ok_or(Error::IdentityMismatch)?);
        let retained_mtp = self.mtp_weights.clone().ok_or(Error::IdentityMismatch)?;
        let ChunkDraft { session, embedding, policy } = draft;
        session
            .with_pending_ring(binding, inputs.txn, |ring, prior, first_needed| {
                let scalar = DraftScalarOwners { actor, scalar_weights, retained_mtp: &retained_mtp };
                let producers = DraftProducers { batched: producer, scalar };
                let ring = DraftRing { ring, prior, first_needed };
                inputs.record_in_ring(rows, producers, ring, DraftExtras { embedding, policy, cancelled })
            })
            .map_err(|error| trace_error("with_pending_ring", error))
    }
}

impl<'ctx> DraftKvInputs<'_, 'ctx> {
    /// The batched producer first; the scalar one only when the batched one falls back.
    fn record_in_ring(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        producers: DraftProducers<'_, 'ctx>,
        draft_ring: DraftRing<'_, 'ctx>,
        extras: DraftExtras<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalDraftKvPending> {
        let DraftProducers { batched: producer, scalar: scalar_owners } = producers;
        let DraftRing { ring, prior, first_needed } = draft_ring;
        let DraftExtras { embedding, policy, cancelled } = extras;
        crate::bringup_trace!(
            "DBG[{:.0}s] draft ring open first_needed={first_needed:?}",
            crate::qwen_forward::original_serve_stack::dbg_el()
        );
        let PromptWeights { binding, dense } = self.weights;
        let mut workspace = dense.native_batch_workspace(binding, self.context)?.ok_or(Error::IdentityMismatch)?;
        let batched_ring = DraftRing { ring: &mut *ring, prior, first_needed };
        let batched = DraftExtras { embedding, policy, cancelled: &mut *cancelled };
        let device = BatchedDraftDevice { producer, workspace: &mut workspace };
        let outcome = self.record_batched(rows, device, batched_ring, batched)?;
        let scalar =
            ScalarFallback { owners: scalar_owners, ring: DraftRing { ring, prior, first_needed }, policy, cancelled };
        let outcome = self.scalar_fallback(outcome, rows, &mut workspace, scalar)?;
        trace_outcome("after scalar fallback", &outcome);
        completed_draft(outcome)
    }

    fn record_batched(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        device: BatchedDraftDevice<'_, 'ctx>,
        draft_ring: DraftRing<'_, 'ctx>,
        extras: DraftExtras<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let BatchedDraftDevice { producer, workspace } = device;
        let DraftRing { ring, prior, first_needed } = draft_ring;
        let DraftExtras { embedding, policy, cancelled } = extras;
        let PromptWeights { binding, dense } = self.weights;
        let sources = FinalPromptSources {
            binding,
            dense,
            mtp: self.moe,
            txn: self.txn,
            preview: self.final_row,
            last_next: self.sample.next(),
        };
        let mut cancelled = cancelled;
        let run = RecordRun { workspace, ring, cancelled: &mut cancelled };
        let embedding = embedding.borrow(binding, self.context)?;
        let request = DraftKvRequest { prior, embedding, first_needed, policy: &policy.kv };
        let outcome = rows.record_original_draft_kv(sources, producer, run, request)?;
        if let OriginalPromptDraftOutcome::Fallback(reason) = &outcome {
            crate::bringup_trace!("DBG fallback reason: {reason:?}");
        }
        trace_outcome("record_original_draft_kv", &outcome);
        Ok(outcome)
    }

    /// The scalar producer runs only when the batched one fell back; any other outcome stands.
    fn scalar_fallback(
        &self,
        outcome: OriginalPromptDraftOutcome,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        fallback: ScalarFallback<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalPromptDraftOutcome> {
        match outcome {
            OriginalPromptDraftOutcome::Fallback(_) => self.record_scalar(rows, workspace, fallback),
            other => Ok(other),
        }
    }

    fn record_scalar(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        fallback: ScalarFallback<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let ScalarFallback { owners, ring: draft_ring, policy, cancelled } = fallback;
        let DraftScalarOwners { actor, scalar_weights, retained_mtp } = owners;
        let DraftRing { ring, prior, first_needed } = draft_ring;
        let PromptWeights { binding, dense } = self.weights;
        let sources = ScalarPromptSources {
            binding,
            dense,
            mtp: retained_mtp,
            txn: self.txn,
            preview: self.final_row,
            last_next: self.sample.next(),
        };
        let run = RecordRun { workspace, ring, cancelled };
        let kv = ScalarDraftKvSources { prior, retained: scalar_weights, policy };
        rows.record_original_scalar_draft_kv(sources, actor, run, ScalarDraftKvRequest { sources: kv, first_needed })
    }
}
