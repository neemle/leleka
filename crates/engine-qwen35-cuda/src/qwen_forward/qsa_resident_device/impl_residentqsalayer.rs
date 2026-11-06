//! Moved out of the parent module by STRA-338: impl ResidentQsaLayer.

#[allow(unused_imports)]
use super::*;

impl<'ctx> ResidentQsaLayer<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        empty: &QsaPrior,
        index: OriginalQsaResidentIndex<'ctx>,
        kv: OriginalQsaMappedJournal<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        empty.validate_extent()?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        cache.validate(binding)?;
        if !empty.0.binding.matches(&binding.identity())
            || empty.next_position() != 0
            || index.next_position() != 0
            || kv.next_position() != 0
        {
            return Err(Error::IdentityMismatch);
        }
        index.validate_context(context).map_err(device_error)?;
        kv.validate_context(context).map_err(device_error)?;
        let entry = cache.qsa(binding, empty.layer().get())?;
        let mut index = index;
        let saved = index.checkpoint(ws).map_err(device_error)?;
        let prefix = kv.empty_prefix().map_err(device_error)?;
        let current = ResidentQsaPrior(Rc::new(Prior {
            binding: binding.identity(),
            owner: empty.0.owner.clone(),
            origin,
            layer: empty.layer(),
            provider: entry.weights.clone(),
            index: saved,
            kv: prefix,
        }));
        Ok(Self { context, index, kv, current })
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
        if !self.current.same_prior(prior)
            || !prior.0.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &prior.0.provider)
            || !prior.0.owner.matches(&self.current.0.owner)
            || prior.0.index.next_position() != prior.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        self.index.validate_context(context).map_err(device_error)?;
        self.index.validate_checkpoint(&prior.0.index).map_err(device_error)?;
        self.kv.validate_prefix(&prior.0.kv).map_err(device_error)?;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    /// Start the layer's KV prefix copy on a side stream before `prepare` runs (LELEKA_PREFILL_QSA_PREFETCH; a no-op with the switch off).
    pub(in crate::qwen_forward) fn begin_prefix(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &ResidentQsaPrior<'ctx>,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
    ) -> Result<()> {
        self.kv.begin_stage_prefix(ws, stage, &prior.0.kv, read).map_err(device_error)
    }
    pub(in crate::qwen_forward) fn prepare<'lease, 'index, 'weights, 'arena, 'loan>(
        &'index mut self,
        binding: &ModelBinding,
        cache: &'weights DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        inputs: &[&InputReady],
        prior: &ResidentQsaPrior<'ctx>,
        producer: &'lease mut OriginalQsaResidentPromptDevice<'ctx>,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaSelection<'lease, 'index, 'weights, 'arena, 'loan, 'ctx>> {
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
        let entry = cache.qsa(binding, layer.get())?;
        for (role, n, k) in [
            (QsaMatrixRole::K, 512, 2560),
            (QsaMatrixRole::V, 512, 2560),
            (QsaMatrixRole::Q, 12288, 2560),
            (QsaMatrixRole::IndexK, 128, 2560),
            (QsaMatrixRole::IndexQ, 512, 2560),
            (QsaMatrixRole::Out, 2560, 6144),
        ] {
            if entry.weights.shape(role) != (k, n) {
                return Err(Error::InvalidDimension);
            }
        }
        let (k, kk) = cache.qsa_matrix(entry, ROLES[0])?;
        let (v, vk) = cache.qsa_matrix(entry, ROLES[1])?;
        let (q, qk) = cache.qsa_matrix(entry, ROLES[2])?;
        let (ik, ikk) = cache.qsa_matrix(entry, ROLES[3])?;
        let (iq, iqk) = cache.qsa_matrix(entry, ROLES[4])?;
        let (out, ok) = cache.qsa_matrix(entry, ROLES[5])?;
        if ikk != QsaMatrixKind::Bf16 || iqk != QsaMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::QsaIndex));
        }
        let selected = producer
            .prepare(
                read,
                ws,
                &mut self.index,
                &prior.0.index,
                OriginalQsaPromptWeights {
                    projections: [k, v, q, ik, iq, out],
                    kinds: [native(kk)?, native(vk)?, native(qk)?, native(ok)?],
                    norms: cache.qsa_norms(entry)?,
                },
            )
            .map_err(device_error)?;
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
        if !self.current.same_prior(&seal.previous)
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &seal.next.0.provider)
            || !seal.next.0.owner.matches(&self.current.0.owner)
        {
            return Err(Error::IdentityMismatch);
        }
        self.index.validate_checkpoint(&seal.next.0.index).map_err(device_error)?;
        self.kv.validate_prefix(&seal.next.0.kv).map_err(device_error)?;
        if self.index.next_position() != seal.next.0.index.next_position()
            || self.kv.next_position() != seal.next.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(ResidentQsaPublication { layer: self, seal })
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

    /// Real session-checkpoint rollback, including branch invalidation. No prior
    /// capability can address overwritten future bytes after this completion.
    pub(in crate::qwen_forward) fn restore(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        prior: &ResidentQsaPrior<'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaPrior<'ctx>> {
        cache.validate(binding)?;
        let origin = session.target_origin()?;
        let context = cache.retained_context(binding, session.mtp_context()?)?;
        if !prior.0.origin.same_session(&origin)
            || !prior.0.binding.matches(&binding.identity())
            || !prior.0.owner.matches(&self.current.0.owner)
            || prior.layer() != self.current.layer()
            || !std::ptr::eq(context, self.context)
        {
            return Err(Error::IdentityMismatch);
        }
        // Attempt both real restorations; preserve the first failure.
        let index = self.index.restore(ws, &prior.0.index).map_err(device_error);
        let kv = self.kv.rollback(ws, &prior.0.kv).map_err(device_error);
        index?;
        kv?;
        self.current = ResidentQsaPrior(Rc::new(Prior {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            origin,
            layer: prior.layer(),
            provider: prior.0.provider.clone(),
            index: prior.0.index.clone(),
            kv: prior.0.kv.clone(),
        }));
        Ok(self.current.clone())
    }
}
