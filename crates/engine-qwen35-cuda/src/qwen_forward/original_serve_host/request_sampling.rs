//! The state OriginalServeHost carries for one request: sampling setup (`RequestSampling`), construction from the
//! session owners, the position and token lineage it ends on, and the settle of the recurrent GDN and PLE priors.
//! Also the A/B switches of the publication (`LELEKA_SERVE_PUBLISH`, `LELEKA_SERVE_ADAPT_DEFER`) and the draft cap.

use super::{
    BoundLayerKind, DraftCompletion, Error, GdnPrior, HostOutcome, HostOwners, OriginalNativeHeadGraphResources,
    OriginalServeHost, OriginalServePool, OriginalVerifier, OriginalVerifyGraphResources, PlePrior, RequestSampling,
    Result, SamplerParams, SamplerPath, ServeFailure, ServeLedger, TargetStepOrigin, driver_error, profile,
    read_ple_history,
};
use crate::qwen_forward::{
    original_mtp_verified_adapter::OriginalMtpDraftReceipt, qsa_index::prompt_device::resident_device::ResidentQsaPrior,
};

/// The resident QSA witnesses of the verified window, indexed by session slot.
type QsaPriors<'ctx> = [Option<ResidentQsaPrior<'ctx>>; 48];
/// The batched index checkpoints of one publication; `None` for the serial path.
type BatchedCheckpoints<'ctx> = Option<Vec<Option<leleka_cuda_driver::OriginalQsaIndexCheckpoint<'ctx>>>>;

/// A fallible host copy of a committed-state slice (the driver refuses what it cannot allocate).
fn boxed_copy<T: Copy>(source: &[T]) -> std::result::Result<Box<[T]>, leleka_cuda_driver::Error> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(source.len()).map_err(|_| leleka_cuda_driver::Error::HostAllocation)?;
    copy.extend_from_slice(source);
    Ok(copy.into_boxed_slice())
}

impl RequestSampling {
    pub(in crate::qwen_forward) fn new(params: SamplerParams, path: SamplerPath) -> Result<Self> {
        params.validate().map_err(|e| driver_error(&e))?;
        Ok(Self { params, path })
    }
    /// `req_sampling`: the head samples only when the request is stochastic or penalized; a greedy request
    /// without history takes the plain argmax even if the flag is set, so setting it is always safe.
    pub(in crate::qwen_forward) fn enabled(&self) -> bool {
        !self.params.greedy || self.params.penalty_last_n > 0
    }
}

pub(super) fn operator_line(what: &str, failure: &ServeFailure) {
    use std::io::Write;
    // Fixed driver strings and error classes only; never request data.
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {what}: {}", failure.describe());
}

impl<'a, 'ctx, P: OriginalServePool<'ctx>> OriginalServeHost<'a, 'ctx, P> {
    /// The decode switches of the binding this host serves over, for the native port wrapped around it.
    pub(in crate::qwen_forward) fn decode_settings(&self) -> crate::settings::DecodeSettings {
        self.binding.settings().decode.clone()
    }
    /// `committed` is the token sequence the session holds (the prompt without its last token); `limit` is
    /// the last position a state may end at. The session must stand exactly there, in step.
    pub(in crate::qwen_forward) fn new(
        owners: HostOwners<'a, 'ctx, P>,
        committed: Vec<i32>,
        limit: u64,
        sampling: RequestSampling,
    ) -> Result<Self> {
        let position = owners.session.target_origin()?.next_position();
        if owners.session.original_state_lag().is_some()
            || committed.len() as u64 != position
            || !std::ptr::eq(owners.context, owners.session.mtp_context()?)
            || owners.binding.kar_ple_binding().is_some() != owners.kar.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        let ledger = ServeLedger::new(committed, limit)?;
        Ok(Self::from_owners(owners, sampling, ledger))
    }
    fn from_owners(owners: HostOwners<'a, 'ctx, P>, sampling: RequestSampling, ledger: ServeLedger) -> Self {
        Self {
            binding: owners.binding,
            dense: owners.dense,
            context: owners.context,
            session: owners.session,
            draft: owners.draft,
            executor: owners.executor,
            kar: owners.kar,
            history: owners.history,
            pool: owners.pool,
            qsa: owners.qsa,
            slots: owners.slots,
            ple_history: owners.ple_history,
            policy: owners.policy,
            sampling,
            ledger,
            window_origin: None,
            launched: None,
            deferred_adaptation: None,
            next_input: None,
        }
    }

    pub(super) fn position(&self) -> Result<u64> {
        Ok(self.session.target_origin()?.next_position())
    }

    /// The session's recurrent GDN and PLE priors, brought to its position from the verifier's canonical
    /// image (one device-to-host transfer per request). Not needed for a request that is followed by a
    /// reset; required before the session is checkpointed or reused as a resume source.
    pub(in crate::qwen_forward) fn settle_state<R>(&mut self, verifier: &mut OriginalVerifier<'ctx, R>) -> Result<()>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let Some(from) = self.session.original_state_lag() else { return Ok(()) };
        let position = self.position()?;
        let rows =
            usize::try_from(position.checked_sub(from).ok_or(Error::InvalidPosition)?).map_err(|_| Error::Overflow)?;
        let base = self.session.original_verified_base()?;
        let gdn = self.gdn_priors(verifier, &base.gdn, rows)?;
        let ple = match base.ple.as_ref() {
            Some(prior) => Some(PlePrior::from_original_verified(prior, rows, read_ple_history(self.ple_history)?)?),
            None => None,
        };
        if let Some(directory) = super::state_probe::directory() {
            let settle = super::state_probe::next_settle();
            for slot in 0..gdn.len() {
                if let (Some(before), Some(after)) = (base.gdn[slot].as_ref(), gdn[slot].as_ref()) {
                    super::state_probe::dump(&directory, settle, &format!("L{slot}-base-state"), before.values());
                    super::state_probe::dump(&directory, settle, &format!("L{slot}-base-hist"), before.history());
                    super::state_probe::dump(&directory, settle, &format!("L{slot}-after-state"), after.values());
                    super::state_probe::dump(&directory, settle, &format!("L{slot}-after-hist"), after.history());
                }
            }
            if let (Some(before), Some(after)) = (base.ple.as_ref(), ple.as_ref()) {
                super::state_probe::dump(&directory, settle, "ple-base", before.history());
                super::state_probe::dump(&directory, settle, "ple-after", after.history());
            }
        }
        self.session.publish_original_resident_state(gdn, ple)
    }
    /// The recurrent GDN priors of the GDN layers, advanced by `rows` from the verifier's canonical image.
    fn gdn_priors<R>(
        &self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        base: &[Option<GdnPrior>; 48],
        rows: usize,
    ) -> Result<[Option<GdnPrior>; 48]>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let mut gdn: [Option<GdnPrior>; 48] = std::array::from_fn(|_| None);
        let mut ordinal = 0usize;
        for layer in self.binding.ordered_layers() {
            if layer.kind() != BoundLayerKind::Gdn {
                continue;
            }
            let slot = layer.index() as usize;
            let prior = base[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            let (values, history) = verifier
                .with_committed_gdn(ordinal, |values, history| Ok((boxed_copy(values)?, boxed_copy(history)?)))
                .map_err(|e| driver_error(&e))?;
            gdn[slot] = Some(GdnPrior::from_original_verified(prior, rows, values, history)?);
            ordinal += 1;
        }
        if ordinal != self.binding.dims().gdn_layers() {
            return Err(Error::IdentityMismatch);
        }
        Ok(gdn)
    }

    /// The tokens the session holds (the prompt without its last token, then every committed window input):
    /// generate.cpp's `consumed`, what a continuing request must start with.
    pub(in crate::qwen_forward) fn committed(&self) -> &[i32] {
        self.ledger.committed()
    }

    /// Whether the MTP draft ring stands at the session's position, so the next request could continue from
    /// the session as is. False after a request that stopped on EOS/length: generate.cpp skips the draft of
    /// the last window, so the ring never received that window's cells.
    pub(in crate::qwen_forward) fn draft_in_step(&self) -> bool {
        !self.ledger.is_failed() && !self.ledger.is_dirty() && self.draft.in_step(self.binding, self.session)
    }

    /// The end of the decode phase: nothing is borrowed from the owners any more except through the
    /// returned outcome. The caller drops the host (releasing its journal reference) before it closes the
    /// verifier and takes the QSA owners back.
    pub(in crate::qwen_forward) fn finish(self) -> HostOutcome {
        let position = self.session.target_origin().map(|o| o.next_position()).unwrap_or(0);
        HostOutcome {
            failed: self.ledger.is_failed(),
            dirty: self.ledger.is_dirty(),
            state_lag: self.session.original_state_lag().is_some(),
            position,
        }
    }
}

impl<'a, 'ctx, P: OriginalServePool<'ctx>> OriginalServeHost<'a, 'ctx, P> {
    /// The MTP actor drafts as many chain steps as it is configured for (`set_max_drafts`); an adaptive round's plan is
    /// applied here (the engine has already bounded it by the request's cap). Equal values cost one comparison.
    pub(super) fn apply_draft_cap(&mut self, max_drafts: usize) -> Result<()> {
        let want = i32::try_from(max_drafts).map_err(|_| Error::Overflow)?;
        let actor = self.executor.mtp_actor(self.binding)?;
        if actor.settings().max_drafts() != want {
            actor.set_max_drafts(want);
        }
        Ok(())
    }

    /// The draft origin the window stood on, once it agrees with `position`; also applies the round's draft cap.
    pub(super) fn admit_draft_origin(&mut self, position: i64, max_drafts: usize) -> Result<TargetStepOrigin> {
        let before = self.window_origin.take().ok_or(Error::IdentityMismatch)?;
        let first = u64::try_from(position).map_err(|_| Error::InvalidPosition)?;
        if before.next_position() != first {
            return Err(Error::IdentityMismatch);
        }
        // The actor drafts the chain length it is configured with: the request's cap, or the adaptive window's
        // plan for this round.
        self.apply_draft_cap(max_drafts)?;
        Ok(before)
    }
    pub(super) fn completion_of(drafted: &OriginalMtpDraftReceipt<'ctx>) -> Result<DraftCompletion> {
        let first_cell = i64::try_from(drafted.first_position()).map_err(|_| Error::Overflow)?
            + i64::try_from(drafted.accepted_row()).map_err(|_| Error::Overflow)?;
        Ok(DraftCompletion {
            ids: drafted.ids().to_vec(),
            probabilities: drafted.probabilities().to_vec(),
            first_cell,
            accepted_row: drafted.accepted_row(),
        })
    }
    /// The resident QSA witnesses advanced over the committed rows, checkpointed from the verifier's journal.
    pub(super) fn checkpoint_rows<R>(
        &mut self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        origin_after: &TargetStepOrigin,
        witnesses: &QsaPriors<'ctx>,
    ) -> Result<QsaPriors<'ctx>>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let mut next: QsaPriors<'ctx> = std::array::from_fn(|_| None);
        let p = profile::span("publish.workspace");
        let mut workspace =
            self.dense.native_batch_workspace(self.binding, self.context)?.ok_or(Error::IdentityMismatch)?;
        drop(p);
        let p = profile::span("publish.index_checkpoint");
        let mut batched = self.batched_checkpoints(verifier, &mut workspace)?;
        drop(p);
        for (journal_layer, &slot) in self.slots.iter().enumerate() {
            let prior = witnesses[slot].as_ref().ok_or(Error::IdentityMismatch)?;
            let at = (journal_layer, origin_after);
            next[slot] = Some(self.checkpoint_layer(verifier, (&mut batched, &mut *workspace), at, prior)?);
        }
        Ok(next)
    }
    /// The index checkpoints in one batch after the commit event (one stream drain, pooled buffers), or none for the
    /// serial path: one by one with a context synchronize each (LELEKA_SERVE_PUBLISH=serial, the earlier path).
    fn batched_checkpoints<R>(
        &self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        workspace: &mut leleka_cuda_driver::NativeBatchWorkspace<'ctx>,
    ) -> Result<BatchedCheckpoints<'ctx>>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        if self.binding.settings().decode.publish_serial {
            return Ok(None);
        }
        let all = verifier.checkpoint_committed_qsa_all(workspace).map_err(|e| driver_error(&e))?;
        Ok(Some(all.into_iter().map(Some).collect()))
    }
    fn checkpoint_layer<R>(
        &self,
        verifier: &mut OriginalVerifier<'ctx, R>,
        (batched, workspace): (&mut BatchedCheckpoints<'ctx>, &mut leleka_cuda_driver::NativeBatchWorkspace<'ctx>),
        (journal_layer, origin_after): (usize, &TargetStepOrigin),
        prior: &ResidentQsaPrior<'ctx>,
    ) -> Result<ResidentQsaPrior<'ctx>>
    where
        R: OriginalVerifyGraphResources<'ctx> + OriginalNativeHeadGraphResources<'ctx>,
    {
        let p = profile::span("publish.index_checkpoint");
        let index = match batched.as_mut() {
            Some(all) => all[journal_layer].take().ok_or(Error::IdentityMismatch)?,
            None => verifier
                .with_committed_qsa(journal_layer, |index| index.checkpoint(workspace))
                .map_err(|e| driver_error(&e))?,
        };
        drop(p);
        let p = profile::span("publish.kv_prefix");
        let kv = self.qsa.committed_mapped_prefix(journal_layer).map_err(|e| driver_error(&e))?;
        drop(p);
        prior.advanced(origin_after.clone(), index, kv)
    }
    pub(super) fn publish_to_session(&mut self, committed: &[i32], next: QsaPriors<'ctx>) -> Result<()> {
        let p = profile::span("publish.session");
        if self.binding.settings().decode.publish_serial {
            self.session.publish_original_verified_rows(committed, self.ledger.limit(), next)?;
        } else {
            // fenced: the commit event was waited and the batched witness checkpoints drained above
            self.session.publish_original_verified_rows_fenced(committed, self.ledger.limit(), next)?;
        }
        drop(p);
        Ok(())
    }
}
