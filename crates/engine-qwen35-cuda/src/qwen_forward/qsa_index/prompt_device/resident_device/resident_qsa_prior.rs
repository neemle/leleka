//! `ResidentQsaPrior`: the lineage witness of a resident QSA layer (index checkpoint plus mapped K/V prefix at one
//! position). Checks it against a session or model identity and re-stamps it: empty lineage onto a new branch,
//! a checkpoint onto the current branch generation, or advanced after the verifier committed rows.

use super::{
    BindingIdentity, Error, LayerId, ModelBinding, OriginalQsaIndexCheckpoint, OriginalQsaMappedPrefix,
    ParkedLayerSpan, Prior, QwenSession, Rc, ResidentQsaPrior, Result, TargetStepOrigin, device_error,
};

impl ResidentQsaPrior<'_> {
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 {
        self.0.index.next_position() as u64
    }
    pub(in crate::qwen_forward) fn layer(&self) -> LayerId {
        self.0.layer
    }
    pub(in crate::qwen_forward) fn same_prior(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub(in crate::qwen_forward) fn validate_for_session(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'_>,
        layer: LayerId,
        end: u64,
    ) -> Result<()> {
        self.validate_for_identity(&binding.identity(), session, layer, end)
    }
    fn check_lineage(&self, identity: &BindingIdentity, layer: LayerId, end: u64) -> Result<()> {
        if !self.0.binding.matches(identity)
            || !self.0.provider.matches(identity, layer.get())
            || layer != self.layer()
            || end != self.next_position()
            || self.0.index.next_position() != self.0.kv.next_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Same check from the model identity alone (the session carries it), for callers without a `ModelBinding`.
    pub(in crate::qwen_forward) fn validate_for_identity(
        &self,
        identity: &BindingIdentity,
        session: &QwenSession<'_>,
        layer: LayerId,
        end: u64,
    ) -> Result<()> {
        self.0.origin.validate_projection_branch(session)?;
        session.validate_resident_qsa_owner(&self.0.owner)?;
        let context = session.mtp_context()?;
        self.check_lineage(identity, layer, end)?;
        self.0.index.validate_retained(context).map_err(device_error)?;
        self.0.kv.validate_retained(context).map_err(device_error)?;
        if context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
}
impl<'ctx> ResidentQsaPrior<'ctx> {
    /// The same layer's lineage after the native verifier committed more rows. The verifier owns the physical
    /// index image and mapped K/V for the whole decode phase; after each commit event the runtime records where
    /// both now end (an index checkpoint and a mapped prefix of the verifier's own journal) as the session's
    /// resident witness. Binding, owner and weight provider are inherited, never re-derived.
    /// The EMPTY lineage (index image and mapped K/V both at position 0) re-stamped onto another branch
    /// generation of the same session. The empty state is content-independent by construction (no cell is
    /// reachable), so a position-0 prior taken at load remains the exact reset target after any number of
    /// restores; any later position is refused.
    pub(in crate::qwen_forward) fn rebased_empty(&self, origin: TargetStepOrigin) -> Result<Self> {
        if self.0.index.next_position() != 0
            || self.0.kv.next_position() != 0
            || origin.next_position() != 0
            || self.0.origin.next_position() != 0
            || !self.0.origin.same_session(&origin)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self(Rc::new(Prior {
            binding: self.0.binding.clone(),
            owner: self.0.owner.clone(),
            origin,
            layer: self.0.layer,
            provider: self.0.provider.clone(),
            index: self.0.index.clone(),
            kv: self.0.kv.clone(),
        })))
    }
    /// The same lineage (index checkpoint and mapped prefix unchanged) stamped with the session's CURRENT branch
    /// generation, for a conversation checkpoint resumed after a restore bumped the generation. Only the logical
    /// fence moves: whether the physical index image and mapped K/V still hold this prefix is decided by their own
    /// epoch/coverage when the layer is restored to it (`ResidentQsaLayer::restore`), and the conversation policy
    /// keeps only checkpoints whose tokens are a prefix of what the session holds.
    pub(in crate::qwen_forward) fn restamped(&self, origin: TargetStepOrigin) -> Result<Self> {
        if origin.next_position() != self.next_position() || !self.0.origin.same_session(&origin) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self(Rc::new(Prior {
            binding: self.0.binding.clone(),
            owner: self.0.owner.clone(),
            origin,
            layer: self.0.layer,
            provider: self.0.provider.clone(),
            index: self.0.index.clone(),
            kv: self.0.kv.clone(),
        })))
    }
    pub(in crate::qwen_forward) fn advanced(
        &self,
        origin: TargetStepOrigin,
        index: OriginalQsaIndexCheckpoint<'ctx>,
        kv: OriginalQsaMappedPrefix,
    ) -> Result<Self> {
        if index.next_position() != kv.next_position() || (index.next_position() as u64) < self.next_position() {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self(Rc::new(Prior {
            binding: self.0.binding.clone(),
            owner: self.0.owner.clone(),
            origin,
            layer: self.0.layer,
            provider: self.0.provider.clone(),
            index,
            kv,
        })))
    }
}
impl ParkedLayerSpan {
    pub(in crate::qwen_forward) fn bytes(&self) -> usize {
        self.kv.len() + self.index.len()
    }
}
