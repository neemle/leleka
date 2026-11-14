//! `ResidentQsaCompleted`: the rows a resident QSA layer completed in one prompt window, before they are sealed.
//! Checks the rows against the inputs and the session, finds a transaction's row, then seals the accepted prefix
//! (index and mapped K/V commit) or aborts. `ResidentSealOwners` names the owners a seal commits through.

use super::resident_qsa_layer::mint;
use super::{
    Context, DenseWeightCache, Error, InputReady, LayerId, ModelBinding, NativeBatchWorkspace,
    OriginalQsaResidentPromptDevice, QsaResident, QwenSession, QwenStepTxn, Rc, ResidentQsaCompleted, ResidentQsaRow,
    ResidentQsaSeal, Result, TokenLayer, device_error,
};

/// The owners a resident QSA prefix seal validates against and commits through: model binding, dense weight cache,
/// original session, prompt producer and native batch workspace.
pub(in crate::qwen_forward) struct ResidentSealOwners<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) cache: &'a DenseWeightCache<'ctx>,
    pub(in crate::qwen_forward) session: &'a QwenSession<'ctx>,
    pub(in crate::qwen_forward) producer: &'a mut OriginalQsaResidentPromptDevice<'ctx>,
    pub(in crate::qwen_forward) workspace: &'a mut NativeBatchWorkspace<'ctx>,
}

impl<'index, 'weights, 'ctx> ResidentQsaCompleted<'index, 'weights, 'ctx> {
    pub(in crate::qwen_forward) fn first(&self) -> u64 {
        self.prior.next_position()
    }
    pub(in crate::qwen_forward) fn rows(&self) -> usize {
        self.identities.len()
    }
    pub(in crate::qwen_forward) fn layer(&self) -> LayerId {
        self.layer
    }
    pub(in crate::qwen_forward) fn validate_rows(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        inputs: &[&InputReady],
    ) -> Result<()> {
        self.origin.validate_projection_branch(session)?;
        cache.validate(binding)?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        self.check_rows_identity(binding, (context, entry), inputs.len())?;
        self.check_input_ids(binding, inputs)?;
        self.kv.validate_prefix(self.appended.final_prefix()).map_err(device_error)
    }
    fn check_rows_identity(
        &self,
        binding: &ModelBinding,
        (context, entry): (&Context<'_>, &QsaResident),
        rows: usize,
    ) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
            || rows != self.identities.len()
            || self.index.rows() != rows
            || self.index.first_position() as u64 != self.first()
            || self.appended.rows() != rows
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_input_ids(&self, binding: &ModelBinding, inputs: &[&InputReady]) -> Result<()> {
        for (input, id) in inputs.iter().zip(&self.identities) {
            if !input.binding_identity().matches(&binding.identity()) {
                return Err(Error::IdentityMismatch);
            }
            id.validate(input.token(), input.position(), self.layer)?;
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn row_for_txn(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<ResidentQsaRow<'_, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        self.check_txn_identity(binding, cache, txn)?;
        let (local, id) = self.txn_row(txn)?;
        let kv = self.appended.prefix_after(local).map_err(device_error)?;
        self.kv.validate_prefix(&kv).map_err(device_error)?;
        Ok(ResidentQsaRow { _prior: &self.prior, identity: id, kv })
    }
    fn check_txn_identity(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The local row of the transaction inside the completed rows and the identity recorded for it.
    fn txn_row(&self, txn: &QwenStepTxn<'_, '_>) -> Result<(usize, TokenLayer)> {
        let local = usize::try_from(txn.position().get().checked_sub(self.first()).ok_or(Error::InvalidPosition)?)
            .map_err(|_| Error::InvalidPosition)?;
        let id = *self.identities.get(local).ok_or(Error::InvalidPosition)?;
        id.validate(txn.token(), txn.position(), self.layer)?;
        txn.validate_input(id.token(), id.position())?;
        Ok((local, id))
    }
    pub(in crate::qwen_forward) fn seal_prefix(
        mut self,
        owners: ResidentSealOwners<'_, 'ctx>,
        inputs: &[&InputReady],
        accepted: usize,
    ) -> Result<ResidentQsaSeal<'ctx>> {
        let ResidentSealOwners { binding, cache, session, producer, workspace: ws } = owners;
        self.validate_rows(binding, cache, session, inputs)?;
        if accepted > self.rows() {
            return Err(Error::InvalidPosition);
        }
        let index = producer.commit_prefix(ws, &mut self.index, accepted).map_err(device_error);
        let kv = self.kv.accept_prefix(ws, &self.appended, accepted).map_err(device_error);
        let index = index?;
        let kv = kv?;
        cache.validate(binding)?;
        cache.retained_context(binding, self.context)?;
        self.origin.validate_projection_branch(session)?;
        let next =
            mint(self.binding, self.prior.0.owner.clone(), self.origin, (self.layer, self.provider), (index, kv));
        Ok(ResidentQsaSeal { context: self.context, previous: self.prior, next, accepted })
    }
    pub(in crate::qwen_forward) fn abort(
        mut self,
        producer: &mut OriginalQsaResidentPromptDevice<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let index = producer.commit_prefix(ws, &mut self.index, 0).map_err(device_error);
        let kv = self.kv.rollback(ws, &self.prior.0.kv).map_err(device_error);
        index?;
        kv
    }
}
