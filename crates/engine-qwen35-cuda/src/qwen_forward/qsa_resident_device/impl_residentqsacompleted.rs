//! Moved out of the parent module by STRA-338: impl ResidentQsaCompleted.

#[allow(unused_imports)]
use super::*;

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
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
            || inputs.len() != self.identities.len()
            || self.index.rows() != inputs.len()
            || self.index.first_position() as u64 != self.first()
            || self.appended.rows() != inputs.len()
        {
            return Err(Error::IdentityMismatch);
        }
        for (input, id) in inputs.iter().zip(&self.identities) {
            if !input.binding_identity().matches(&binding.identity()) {
                return Err(Error::IdentityMismatch);
            }
            id.validate(input.token(), input.position(), self.layer)?;
        }
        self.kv.validate_prefix(self.appended.final_prefix()).map_err(device_error)
    }
    pub(in crate::qwen_forward) fn row_for_txn(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<ResidentQsaRow<'_, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_projection_branch(&self.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &self.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        let local = usize::try_from(txn.position().get().checked_sub(self.first()).ok_or(Error::InvalidPosition)?)
            .map_err(|_| Error::InvalidPosition)?;
        let id = *self.identities.get(local).ok_or(Error::InvalidPosition)?;
        id.validate(txn.token(), txn.position(), self.layer)?;
        txn.validate_input(id.token(), id.position())?;
        let kv = self.appended.prefix_after(local).map_err(device_error)?;
        self.kv.validate_prefix(&kv).map_err(device_error)?;
        Ok(ResidentQsaRow { _prior: &self.prior, identity: id, kv })
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn seal_prefix(
        mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        inputs: &[&InputReady],
        producer: &mut OriginalQsaResidentPromptDevice<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        accepted: usize,
    ) -> Result<ResidentQsaSeal<'ctx>> {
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
        let next = ResidentQsaPrior(Rc::new(Prior {
            binding: self.binding,
            owner: self.prior.0.owner.clone(),
            origin: self.origin,
            layer: self.layer,
            provider: self.provider,
            index,
            kv,
        }));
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
