//! `ResidentQsaLayer` lifecycle: construction from an empty lineage, validation of a prior, prepare of a prompt
//! window, prefix prefetch, publication of a seal and restore to a session checkpoint. Holds the resident index
//! image and mapped K/V journal; rows are provenance only, never a host image.

use super::{
    BindingIdentity, Context, DenseWeightCache, Error, InputReady, LayerId, ModelBinding, NativeBatchWorkspace,
    OriginalDeviceGrRead, OriginalQsaIndexCheckpoint, OriginalQsaMappedJournal, OriginalQsaMappedPrefix,
    OriginalQsaPromptWeights, OriginalQsaResidentIndex, OriginalQsaResidentTransport, Prior, QsaOwner, QsaPrior,
    QsaResident, QsaWeights, QwenSession, Rc, ResidentContinuation, ResidentPrepareDevices, ResidentQsaLayer,
    ResidentQsaOwners, ResidentQsaPrior, ResidentQsaPublication, ResidentQsaSeal, ResidentQsaSelection, Result,
    TargetStepOrigin, TokenLayer, check_prompt_shapes, device_error, prompt_kinds, prompt_projections,
};

impl<'ctx> ResidentQsaLayer<'ctx> {
    pub(in crate::qwen_forward) fn new(
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        empty: &QsaPrior,
        mut index: OriginalQsaResidentIndex<'ctx>,
        kv: OriginalQsaMappedJournal<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        let (origin, context) = Self::empty_guards(binding, cache, session, empty)?;
        check_empty(binding, empty, &index, &kv)?;
        index.validate_context(context).map_err(device_error)?;
        kv.validate_context(context).map_err(device_error)?;
        let entry = cache.qsa(binding, empty.layer().get())?;
        let saved = index.checkpoint(ws).map_err(device_error)?;
        let prefix = kv.empty_prefix().map_err(device_error)?;
        let owner = empty.0.owner.clone();
        let current = mint(binding.identity(), owner, origin, (empty.layer(), entry.weights.clone()), (saved, prefix));
        Ok(Self { context, index, kv, current })
    }
    /// The guards of `new` before the device handles are touched: the empty extent, the step origin and the context.
    fn empty_guards(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        empty: &QsaPrior,
    ) -> Result<(TargetStepOrigin, &'ctx Context<'ctx>)> {
        empty.validate_extent()?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        cache.validate(binding)?;
        Ok((origin, context))
    }
    pub(in crate::qwen_forward) fn current(&self) -> ResidentQsaPrior<'ctx> {
        self.current.clone()
    }
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        prior: &ResidentQsaPrior<'ctx>,
    ) -> Result<()> {
        cache.validate(binding)?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        let entry = cache.qsa(binding, prior.layer().get())?;
        prior.0.origin.validate_projection_branch(session)?;
        self.check_prior_identity(binding, (context, entry), prior)?;
        self.validate_device(context, prior)
    }
    fn check_prior_identity(
        &self,
        binding: &ModelBinding,
        (context, entry): (&Context<'_>, &QsaResident),
        prior: &ResidentQsaPrior<'ctx>,
    ) -> Result<()> {
        if !self.current.same_prior(prior)
            || !prior.0.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &prior.0.provider)
            || !prior.0.owner.matches(&self.current.0.owner)
            || prior.0.index.next_position() != prior.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn validate_device(&self, context: &Context<'_>, prior: &ResidentQsaPrior<'ctx>) -> Result<()> {
        self.index.validate_context(context).map_err(device_error)?;
        self.index.validate_checkpoint(&prior.0.index).map_err(device_error)?;
        self.kv.validate_prefix(&prior.0.kv).map_err(device_error)?;
        Ok(())
    }
    /// Start the layer's KV prefix copy on a side stream before `prepare` runs (LELEKA_PREFILL_QSA_PREFETCH; a no-op
    /// with the switch off).
    pub(in crate::qwen_forward) fn begin_prefix(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &ResidentQsaPrior<'ctx>,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
    ) -> Result<()> {
        self.kv.begin_stage_prefix(ws, stage, &prior.0.kv, read).map_err(device_error)
    }
    /// The pre-device guards of `prepare`: the layer, the step origin, and one identity per input row.
    fn begin_prepare(
        &self,
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        inputs: &[&InputReady],
        prior: &ResidentQsaPrior<'ctx>,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
    ) -> Result<(TargetStepOrigin, LayerId, Vec<TokenLayer>)> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        self.validate(binding, cache, session, prior)?;
        let origin = session.target_origin()?;
        let layer = prior.layer();
        if inputs.is_empty()
            || inputs.len() > 8192
            || read.rows() != inputs.len()
            || !read.context_matches(self.context)
        {
            return Err(Error::IdentityMismatch);
        }
        let identities = resident_identities(binding, inputs, prior, layer)?;
        Ok((origin, layer, identities))
    }
    pub(in crate::qwen_forward) fn prepare<'lease, 'index, 'weights, 'arena, 'loan>(
        &'index mut self,
        owners: ResidentQsaOwners<'_, 'weights, 'ctx>,
        inputs: &[&InputReady],
        prior: &ResidentQsaPrior<'ctx>,
        devices: ResidentPrepareDevices<'lease, '_, 'arena, 'loan, 'ctx>,
    ) -> Result<ResidentQsaSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        let ResidentPrepareDevices { producer, read, workspace: ws } = devices;
        let (origin, layer, identities) = self.begin_prepare(owners, inputs, prior, &read)?;
        let entry = cache.qsa(binding, layer.get())?;
        let weights = resident_weights(cache, entry, self.context)?;
        let from = ResidentContinuation { resident: &mut self.index, prior: &prior.0.index };
        let selected = producer.prepare(read, ws, from, weights).map_err(device_error)?;
        origin.validate(session)?;
        cache.validate(binding)?;
        Ok(ResidentQsaSelection {
            binding: binding.identity(),
            origin,
            context: self.context,
            layer,
            prior: prior.clone(),
            provider: entry.weights.clone(),
            identities,
            selected,
            kv: &mut self.kv,
        })
    }
    /// Publish only an actual drained replay seal. Root must complete all twelve
    /// seals and all genuine joint guards before this actual canonical assignment.
    pub(in crate::qwen_forward) fn prepare_publication<'layer>(
        &'layer mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        seal: ResidentQsaSeal<'ctx>,
    ) -> Result<ResidentQsaPublication<'layer, 'ctx>> {
        cache.validate(binding)?;
        seal.next.validate_for_session(binding, session, seal.next.layer(), seal.end())?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        let entry = cache.qsa(binding, seal.next.layer().get())?;
        self.check_seal_identity((context, entry), &seal)?;
        self.check_seal_extent(&seal)?;
        Ok(ResidentQsaPublication { layer: self, seal })
    }
    fn check_seal_identity(
        &self,
        (context, entry): (&Context<'_>, &QsaResident),
        seal: &ResidentQsaSeal<'ctx>,
    ) -> Result<()> {
        if !self.current.same_prior(&seal.previous)
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &seal.next.0.provider)
            || !seal.next.0.owner.matches(&self.current.0.owner)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_seal_extent(&self, seal: &ResidentQsaSeal<'ctx>) -> Result<()> {
        self.index.validate_checkpoint(&seal.next.0.index).map_err(device_error)?;
        self.kv.validate_prefix(&seal.next.0.kv).map_err(device_error)?;
        if self.index.next_position() != seal.next.0.index.next_position()
            || self.kv.next_position() != seal.next.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn publish(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        seal: ResidentQsaSeal<'ctx>,
    ) -> Result<ResidentQsaPrior<'ctx>> {
        Ok(self.prepare_publication(binding, cache, session, seal)?.publish_validated())
    }

    fn check_restore_identity(
        &self,
        binding: &ModelBinding,
        (origin, context): (&TargetStepOrigin, &Context<'_>),
        prior: &ResidentQsaPrior<'ctx>,
    ) -> Result<()> {
        if !prior.0.origin.same_session(origin)
            || !prior.0.binding.matches(&binding.identity())
            || !prior.0.owner.matches(&self.current.0.owner)
            || prior.layer() != self.current.layer()
            || !std::ptr::eq(context, self.context)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Real session-checkpoint rollback, including branch invalidation. No prior
    /// capability can address overwritten future bytes after this completion.
    pub(in crate::qwen_forward) fn restore(
        &mut self,
        owners: ResidentQsaOwners<'_, '_, 'ctx>,
        prior: &ResidentQsaPrior<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaPrior<'ctx>> {
        let ResidentQsaOwners { binding, cache, session } = owners;
        cache.validate(binding)?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        self.check_restore_identity(binding, (&origin, context), prior)?;
        // Attempt both real restorations; preserve the first failure.
        let index = self.index.restore(ws, &prior.0.index).map_err(device_error);
        let kv = self.kv.rollback(ws, &prior.0.kv).map_err(device_error);
        index?;
        kv?;
        self.current = rehome(&prior.0, origin, (prior.0.index.clone(), prior.0.kv.clone()));
        Ok(self.current.clone())
    }
}

/// The empty-lineage fence of `ResidentQsaLayer::new`: nothing has been appended yet.
fn check_empty(
    binding: &ModelBinding,
    empty: &QsaPrior,
    index: &OriginalQsaResidentIndex<'_>,
    kv: &OriginalQsaMappedJournal<'_>,
) -> Result<()> {
    if !empty.0.binding.matches(&binding.identity())
        || empty.next_position() != 0
        || index.next_position() != 0
        || kv.next_position() != 0
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// A fresh lineage witness over the given device checkpoint and mapped prefix.
pub(super) fn mint<'ctx>(
    binding: BindingIdentity,
    owner: QsaOwner,
    origin: TargetStepOrigin,
    (layer, provider): (LayerId, Rc<QsaWeights>),
    (index, kv): (OriginalQsaIndexCheckpoint<'ctx>, OriginalQsaMappedPrefix),
) -> ResidentQsaPrior<'ctx> {
    ResidentQsaPrior(Rc::new(Prior { binding, owner, origin, layer, provider, index, kv }))
}
/// The lineage of `base` re-homed to `origin` over the given device checkpoint and mapped prefix.
pub(super) fn rehome<'ctx>(
    base: &Prior<'ctx>,
    origin: TargetStepOrigin,
    device: (OriginalQsaIndexCheckpoint<'ctx>, OriginalQsaMappedPrefix),
) -> ResidentQsaPrior<'ctx> {
    let (binding, owner) = (base.binding.clone(), base.owner.clone());
    mint(binding, owner, origin, (base.layer, base.provider.clone()), device)
}
/// One identity per input row, each at the position right after the prior's end.
fn resident_identities(
    binding: &ModelBinding,
    inputs: &[&InputReady],
    prior: &ResidentQsaPrior<'_>,
    layer: LayerId,
) -> Result<Vec<TokenLayer>> {
    let mut identities = Vec::new();
    identities.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
    for (local, input) in inputs.iter().enumerate() {
        if !input.binding_identity().matches(&binding.identity())
            || input.position().get() != prior.next_position().checked_add(local as u64).ok_or(Error::Overflow)?
        {
            return Err(Error::IdentityMismatch);
        }
        identities.push(TokenLayer::new(input.token(), input.position(), layer));
    }
    Ok(identities)
}
/// The projection buffers and native kinds of one layer's QSA weights; the kinds are converted after the buffers.
fn resident_weights<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    entry: &QsaResident,
    context: &Context<'ctx>,
) -> Result<OriginalQsaPromptWeights<'a, 'ctx>> {
    check_prompt_shapes(entry, context)?;
    let (projections, kinds) = prompt_projections(cache, entry)?;
    let (kinds, out_kind) = prompt_kinds(kinds)?;
    Ok(OriginalQsaPromptWeights { projections, kinds, out_kind, norms: cache.qsa_norms(entry)? })
}
