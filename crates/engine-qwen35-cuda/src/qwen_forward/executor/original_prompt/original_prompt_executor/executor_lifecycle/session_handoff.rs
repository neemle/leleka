//! Session handoff of the executor: the resident QSA owners lent to the native verifier for a decode phase and taken
//! back, and the checkpoint, park, import and restore of the session point (prefix cache, request reset).

use super::{
    DenseWeightCache, Error, ModelBinding, OriginalPromptExecutor, OriginalSessionCheckpoint, ParkedBlock,
    ParkedSession, PromptWeights, QwenSession, ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, Result,
    SpanExport,
};
use crate::qwen_forward::session::original_prompt::ParkedPoint;

/// The index image and mapped K/V journal of each of the resident QSA layers, by layer slot.
type QsaOwners<'ctx> =
    [Option<(leleka_cuda_driver::OriginalQsaResidentIndex<'ctx>, leleka_cuda_driver::OriginalQsaMappedJournal<'ctx>)>;
        48];

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// The sparse attention layers of the model whose owners the executor keeps resident.
    fn qsa_layers(&self) -> usize {
        self.context.dims().qsa_layers()
    }
    /// One-way handoff of the resident QSA layers (index image + mapped K/V) to the native
    /// verifier for a decode phase. All of them are validated before any is moved, so a refusal leaves the
    /// executor whole. While the owners are out the executor cannot run a prompt transaction; `adopt_qsa_owners`
    /// takes the very same physical owners back.
    #[allow(clippy::type_complexity)]
    pub(in crate::qwen_forward) fn take_qsa_owners(
        &mut self,
    ) -> Result<
        [Option<(
            leleka_cuda_driver::OriginalQsaResidentIndex<'ctx>,
            leleka_cuda_driver::OriginalQsaMappedJournal<'ctx>,
        )>; 48],
    > {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        for layer in self.layers.iter().flatten() {
            layer.check_handoff()?;
        }
        if self.layers.iter().flatten().count() != self.qsa_layers() {
            return Err(Error::IdentityMismatch);
        }
        let mut owners: QsaOwners<'ctx> = std::array::from_fn(|_| None);
        for (slot, layer) in self.layers.iter_mut().enumerate() {
            if let Some(layer) = layer.take() {
                // the session keeps the lineage prior; only the physical owners travel
                let (index, kv, _prior) = layer.into_verifier_owners()?;
                owners[slot] = Some((index, kv));
            }
        }
        Ok(owners)
    }
    /// The reverse of `take_qsa_owners`, after the verifier closed and its journal returned the owners.
    /// Each layer is rebuilt at the session's current lineage witness and its physical image rolled back to
    /// it (a no-op copy when the last window committed; the repair when a window was abandoned). The
    /// roll-back mints a fresh witness object per layer for the SAME lineage, so the session adopts those
    /// objects before the layers can be used again (a layer and the session must name one witness).
    pub(in crate::qwen_forward) fn adopt_qsa_owners(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &mut QwenSession<'ctx>,
        owners: QsaOwners<'ctx>,
    ) -> Result<()> {
        if self.failed || self.context.is_poisoned() || self.layers.iter().any(Option::is_some) {
            return Err(Error::IdentityMismatch);
        }
        if let Some(error) = self.rebuild_qsa_layers(binding, dense, session, owners)? {
            self.failed = true;
            return Err(error);
        }
        let current: [Option<ResidentQsaPrior<'ctx>>; 48] =
            std::array::from_fn(|slot| self.layers[slot].as_ref().map(ResidentQsaLayer::current));
        let adopted = session.adopt_original_qsa_witnesses(current);
        if adopted.is_err() {
            self.failed = true;
        }
        adopted
    }
    /// Rebuilds every returned layer at the session's lineage witness; the first refusal is returned, not raised,
    /// so that every owner is still consumed.
    fn rebuild_qsa_layers(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &mut QwenSession<'ctx>,
        owners: QsaOwners<'ctx>,
    ) -> Result<Option<Error>> {
        let witnesses = session.original_qsa_witnesses()?;
        let context = dense.retained_context(binding, session.mtp_context()?)?;
        let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let mut first = None;
        for (slot, owner) in owners.into_iter().enumerate() {
            let Some((index, kv)) = owner else { continue };
            let rebuilt = witnesses[slot].clone().ok_or(Error::IdentityMismatch).and_then(|prior| {
                let owners = ResidentQsaOwners { binding, cache: dense, session };
                ResidentQsaLayer::from_verifier_owners(owners, index, kv, prior, &mut workspace)
            });
            match rebuilt {
                Ok(layer) => self.layers[slot] = Some(layer),
                Err(error) => {
                    first.get_or_insert(error);
                }
            }
        }
        drop(workspace);
        Ok(first)
    }
    /// The session's Original checkpoint (position, predecessors, PLE/GDN priors and the resident QSA
    /// witnesses). Refused while the recurrent priors lag a verified-window publication.
    pub(in crate::qwen_forward) fn checkpoint_session(
        &mut self,
        binding: &ModelBinding,
        session: &mut QwenSession<'ctx>,
    ) -> Result<OriginalSessionCheckpoint<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if self.layers.iter().flatten().count() != self.qsa_layers() {
            return Err(Error::IdentityMismatch);
        }
        session.original_checkpoint(binding)
    }
    /// Prefix cache: park the point the session stands at (see `ParkedSession`).
    pub(in crate::qwen_forward) fn park_session(
        &mut self,
        binding: &ModelBinding,
        session: &mut QwenSession<'ctx>,
    ) -> Result<ParkedSession> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if self.layers.iter().flatten().count() != self.qsa_layers() {
            return Err(Error::IdentityMismatch);
        }
        session.park_original(binding, &self.layers)
    }
    /// Prefix cache: the cells `first..first + tokens` of the resident layers as plain bytes.
    pub(in crate::qwen_forward) fn park_block(
        &self,
        session: &QwenSession<'ctx>,
        first: usize,
        tokens: usize,
    ) -> Result<ParkedBlock> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if self.layers.iter().flatten().count() != self.qsa_layers() {
            return Err(Error::IdentityMismatch);
        }
        let mode = self.span_export()?;
        session.park_block(&self.layers, first, tokens, mode)
    }
    /// How this park reads the layers out: with `LELEKA_PREFIX_PARK_FAST` the context is drained here once, for all
    /// layers, instead of once per layer inside each read (nothing is enqueued between the reads).
    fn span_export(&self) -> Result<SpanExport> {
        if !self.park_fast {
            return Ok(SpanExport::Checked);
        }
        let _p = crate::qwen_forward::original_serve_profile::span("prefix.export_drain");
        self.context.synchronize().map_err(|_| Error::CudaExecution)?;
        Ok(SpanExport::Drained)
    }
    /// Prefix cache: make the session and the layers stand at `parked`, writing `blocks`. A failure poisons
    /// the executor, as for `restore_session`.
    pub(in crate::qwen_forward) fn import_session(
        &mut self,
        weights: PromptWeights<'_, 'ctx>,
        session: &mut QwenSession<'ctx>,
        parked: &ParkedSession,
        blocks: &[&ParkedBlock],
    ) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let PromptWeights { binding, dense } = weights;
        let point = ParkedPoint { session: parked, blocks };
        let imported = session.import_parked(PromptWeights::new(binding, dense), &mut self.layers, point);
        if imported.is_err() {
            self.failed = true;
        }
        imported
    }
    /// Roll the session AND the physical resident layers back to `checkpoint` (a request reset to the
    /// empty prompt, or an abandoned prompt transaction). A failure poisons the executor.
    pub(in crate::qwen_forward) fn restore_session(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &mut QwenSession<'ctx>,
        checkpoint: &OriginalSessionCheckpoint<'ctx>,
    ) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        let restored = session.restore_original_checkpoint(binding, dense, &mut self.layers, checkpoint);
        if restored.is_err() {
            self.failed = true;
        }
        restored
    }
    /// Whether the resident layers are home (a prompt transaction can run).
    pub(in crate::qwen_forward) fn qsa_owners_home(&self) -> bool {
        self.layers.iter().flatten().count() == self.qsa_layers()
    }
    pub(in super::super::super) fn validate(
        &self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
    ) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, session.mtp_context()?)
            || dense.native_prompt_capacity(binding, self.context)? != self.capacity
        {
            return Err(Error::IdentityMismatch);
        }
        dense.validate(binding)?;
        Ok(())
    }
}
