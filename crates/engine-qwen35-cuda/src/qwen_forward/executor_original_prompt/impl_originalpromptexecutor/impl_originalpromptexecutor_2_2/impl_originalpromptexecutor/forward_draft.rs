//! STRA-338 size: the draft-KV phase of `OriginalPromptExecutor::forward`.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::prompt_device_rows::{DraftKvRequest, FinalPromptSources, ScalarDraftKvRequest};
use leleka_cuda_driver::{
    MtpInt8Snapshot, MtpOriginalInt8, NativeBatchWorkspace, OriginalMtpActor, RecordRun, ScalarDraftKvSources,
};

/// The read-only inputs both draft-KV producers (batched and scalar fallback) take from the chunk.
struct DraftKvInputs<'a, 'ctx> {
    binding: &'a ModelBinding,
    dense: &'a DenseWeightCache<'ctx>,
    moe: &'a MoeWeightCache<'ctx>,
    txn: &'a OriginalPromptTxn<'a, 'ctx>,
    final_row: &'a PromptDeviceFinal,
    sample: &'a OriginalPromptSample,
    context: &'ctx Context<'ctx>,
}

/// The batched draft producer and the batch workspace it records through.
struct BatchedDraftDevice<'a, 'ctx> {
    producer: &'a mut OriginalMtpPrefill<'ctx>,
    workspace: &'a mut NativeBatchWorkspace<'ctx>,
}

/// The ring and its snapshot the draft KV is written into, and the first position that is still needed.
type DraftRing<'a, 'ctx> = (&'a mut MtpOriginalInt8<'ctx>, &'a MtpInt8Snapshot, usize);

/// The scalar fallback's actor, retained scalar weights and retained MTP weights.
type DraftScalarOwners<'a, 'ctx> = (
    &'a mut OriginalMtpActor<'ctx>,
    std::rc::Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    &'a RetainedOriginalMtpWeights<'ctx>,
);

/// The scalar fallback's actor and the retained MTP weights its matrices are checked against.
struct ScalarProducer<'a, 'ctx> {
    actor: &'a mut OriginalMtpActor<'ctx>,
    retained_mtp: &'a RetainedOriginalMtpWeights<'ctx>,
}

/// The owners of the two producers: the batched one and the scalar fallback's.
type DraftProducers<'a, 'ctx> = (&'a mut OriginalMtpPrefill<'ctx>, DraftScalarOwners<'a, 'ctx>);

/// The embedding, scalar policy and cancellation the producers share.
type DraftExtras<'a, 'ctx, C> = (&'a OriginalPromptEmbedding<'ctx>, (&'a OriginalMtpScalarPolicy, &'a mut C));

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
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_draft_kv(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        moe: &MoeWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        chunk: (&mut PromptDeviceRows<'_, '_, '_, 'ctx>, &PromptDeviceFinal, &OriginalPromptSample),
        draft_args: DraftArgs<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<OriginalDraftKvPending> {
        let draft_span = prof::span(PStage::DraftKv, Some(self.context as &dyn prof::Drain));
        let draft_kv = self.draft_kv_in_ring(binding, dense, moe, txn, chunk, draft_args, cancelled)?;
        trace_step("forward: draft kv ok");
        drop(draft_span);
        Ok(draft_kv)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_kv_in_ring(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        moe: &MoeWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        (rows, final_row, sample): (&mut PromptDeviceRows<'_, '_, '_, 'ctx>, &PromptDeviceFinal, &OriginalPromptSample),
        (draft, embedding, policy): DraftArgs<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<OriginalDraftKvPending> {
        let producer = self.mtp_prefill.as_mut().ok_or(Error::IdentityMismatch)?;
        // The scalar (short prompt) fallback must run on the drafter's OWN scalar owner: the ring of the shared
        // layout is paired with that owner's main arena, a standalone owner is refused with InvalidQwenShape.
        let (context, max_t) = (self.context, self.max_t);
        let scalar = self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding, context, max_t)?;
        let scalar_weights = std::rc::Rc::clone(self.mtp_scalar_weights.as_ref().ok_or(Error::IdentityMismatch)?);
        let retained_mtp = self.mtp_weights.clone().ok_or(Error::IdentityMismatch)?;
        let inputs = DraftKvInputs { binding, dense, moe, txn, final_row, sample, context };
        draft
            .with_pending_ring(binding, txn, |ring, prior, first_needed| {
                let producers = (producer, (scalar, scalar_weights, &retained_mtp));
                inputs.record_in_ring(rows, producers, (ring, prior, first_needed), (embedding, (policy, cancelled)))
            })
            .map_err(|error| trace_error("with_pending_ring", error))
    }
}

impl<'ctx> DraftKvInputs<'_, 'ctx> {
    /// The batched producer first; the scalar one only when the batched one falls back.
    fn record_in_ring(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        (producer, scalar_owners): DraftProducers<'_, 'ctx>,
        (ring, prior, first_needed): DraftRing<'_, 'ctx>,
        (embedding, (policy, cancelled)): DraftExtras<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalDraftKvPending> {
        crate::bringup_trace!(
            "DBG[{:.0}s] draft ring open first_needed={first_needed:?}",
            crate::qwen_forward::original_serve_stack::dbg_el()
        );
        let mut workspace =
            self.dense.native_batch_workspace(self.binding, self.context)?.ok_or(Error::IdentityMismatch)?;
        let batched_ring = (&mut *ring, prior, first_needed);
        let batched = (embedding, (policy, &mut *cancelled));
        let device = BatchedDraftDevice { producer, workspace: &mut workspace };
        let outcome = self.record_batched(rows, device, batched_ring, batched)?;
        let scalar = (scalar_owners, (ring, prior, first_needed), (policy, cancelled));
        let outcome = self.scalar_fallback(outcome, rows, &mut workspace, scalar)?;
        trace_outcome("after scalar fallback", &outcome);
        completed_draft(outcome)
    }

    fn record_batched(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        device: BatchedDraftDevice<'_, 'ctx>,
        (ring, prior, first_needed): DraftRing<'_, 'ctx>,
        (embedding, (policy, cancelled)): DraftExtras<'_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let BatchedDraftDevice { producer, workspace } = device;
        let sources = FinalPromptSources {
            binding: self.binding,
            dense: self.dense,
            mtp: self.moe,
            txn: self.txn,
            preview: self.final_row,
            last_next: self.sample.next(),
        };
        let mut cancelled = cancelled;
        let run = RecordRun { workspace, ring, cancelled: &mut cancelled };
        let embedding = embedding.borrow(self.binding, self.context)?;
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
        (owners, ring, (policy, cancelled)): (
            DraftScalarOwners<'_, 'ctx>,
            DraftRing<'_, 'ctx>,
            (&OriginalMtpScalarPolicy, &mut impl FnMut() -> bool),
        ),
    ) -> Result<OriginalPromptDraftOutcome> {
        match outcome {
            OriginalPromptDraftOutcome::Fallback(_) => {
                let (actor, retained, retained_mtp) = owners;
                let (ring, prior, first_needed) = ring;
                let sources = ScalarDraftKvSources { prior, retained, policy };
                let request = ScalarDraftKvRequest { sources, first_needed };
                let run = RecordRun { workspace, ring, cancelled };
                self.record_scalar(rows, ScalarProducer { actor, retained_mtp }, run, request)
            }
            other => Ok(other),
        }
    }

    fn record_scalar(
        &self,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        producer: ScalarProducer<'_, 'ctx>,
        run: RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        request: ScalarDraftKvRequest<'_, 'ctx>,
    ) -> Result<OriginalPromptDraftOutcome> {
        let sources = FinalPromptSources {
            binding: self.binding,
            dense: self.dense,
            mtp: producer.retained_mtp,
            txn: self.txn,
            preview: self.final_row,
            last_next: self.sample.next(),
        };
        rows.record_original_scalar_draft_kv(sources, producer.actor, run, request)
    }
}
