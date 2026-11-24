//! Canonical mode17 state is the real completed INT8 owner, never decoded FP16.
//! Chronological candidates are published by the existing genuine session journal.
use super::{
    BindingIdentity, Directory, Error, LayerId, QsaOwner, QsaPending, QsaPrior, Rc, Result, State, TokenLayer,
    driver_error, validate_values,
};
use leleka_cuda_driver::{QsaKvSnapshot, QsaPromptIndexPrefix, QsaPromptKv};
impl QsaPrior {
    pub(in crate::qwen_forward) fn empty_native(
        binding: BindingIdentity,
        owner: &QsaOwner,
        layer: LayerId,
        kv: &QsaPromptKv<'_>,
    ) -> Result<Self> {
        let snapshot = kv.empty_snapshot().map_err(driver_error)?;
        kv.validate_snapshot(&snapshot).map_err(driver_error)?;
        if snapshot.next_position() != 0 {
            return Err(Error::InvalidPosition);
        }
        let mut prior = Self::empty(binding, owner, layer)?;
        Rc::get_mut(&mut prior.0).ok_or(Error::IdentityMismatch)?.native_kv = Some(snapshot);
        prior.validate_extent()?;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn native_snapshot(&self, kv: &QsaPromptKv<'_>) -> Result<&QsaKvSnapshot> {
        self.validate_extent()?;
        let snapshot = self.0.native_kv.as_ref().ok_or(Error::IdentityMismatch)?;
        kv.validate_snapshot(snapshot).map_err(driver_error)?;
        Ok(snapshot)
    }
    pub(in crate::qwen_forward) fn has_native_kv(&self) -> bool {
        self.0.native_kv.is_some()
    }
    pub(in crate::qwen_forward) fn native_host_payload_bytes(&self) -> Result<usize> {
        self.validate_extent()?;
        let snapshot = self.0.native_kv.as_ref().ok_or(Error::IdentityMismatch)?;
        snapshot.encoded_bytes().checked_add(snapshot.metadata_bytes()).ok_or(Error::Overflow)
    }
}
impl QsaPending {
    /// Called only after the authenticated PromptIndexBatch producer has derived
    /// this prefix from its actual transaction, and completed append named its row.
    pub(in crate::qwen_forward) fn from_prompt_completion(
        prior: &QsaPrior,
        identity: TokenLayer,
        snapshot: QsaKvSnapshot,
        index: QsaPromptIndexPrefix<'_>,
        kv: &QsaPromptKv<'_>,
    ) -> Result<Self> {
        let old = prior.native_snapshot(kv)?;
        let pos = usize::try_from(prior.next_position()).map_err(|_| Error::Overflow)?;
        let end = pos.checked_add(1).ok_or(Error::Overflow)?;
        Self::admit_completion(prior, identity, (&snapshot, &index), (old, pos, end), kv)?;
        let pooled = Self::completed_pooled(prior, &index, end)?;
        let tail = index.tail().try_into().map_err(|_| Error::InvalidDimension)?;
        let dead = index.dead().try_into().map_err(|_| Error::InvalidDimension)?;
        let next = QsaPrior(Rc::new(State {
            parent: Rc::downgrade(&prior.0),
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            layer: prior.layer(),
            next_position: end as u64,
            pages: Directory::new(),
            pooled,
            tail,
            dead,
            native_kv: Some(snapshot),
        }));
        next.validate_extent()?;
        Ok(Self { prior: prior.clone(), next, identity })
    }
    /// The completion continues the prior by exactly one cell of the same owner, and its index prefix is finite.
    fn admit_completion(
        prior: &QsaPrior,
        identity: TokenLayer,
        (snapshot, index): (&QsaKvSnapshot, &QsaPromptIndexPrefix<'_>),
        (old, pos, end): (&QsaKvSnapshot, usize, usize),
        kv: &QsaPromptKv<'_>,
    ) -> Result<()> {
        if Self::foreign_completion(prior, identity, (snapshot, index), (old, pos, end)) {
            return Err(Error::IdentityMismatch);
        }
        kv.validate_snapshot(snapshot).map_err(driver_error)?;
        validate_values(index.pooled(), (end / 4) * 128)?;
        validate_values(index.tail(), 384)?;
        validate_values(index.dead(), 128)?;
        if pos != 0 && index.dead().iter().zip(prior.0.dead.iter()).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The completion is past the context, or not the prior's next cell of the same owner.
    fn foreign_completion(
        prior: &QsaPrior,
        identity: TokenLayer,
        (snapshot, index): (&QsaKvSnapshot, &QsaPromptIndexPrefix<'_>),
        (old, pos, end): (&QsaKvSnapshot, usize, usize),
    ) -> bool {
        end as u64 > prior.0.binding.bound_cells()
            || identity.layer() != prior.layer()
            || identity.position().get() != pos as u64
            || snapshot.next_position() != end
            || index.end_position() as usize != end
            || !old.owner_id().same_owner(&snapshot.owner_id())
    }
    /// Preserve the persistent predecessor directory. A completed block adds
    /// one genuine key; future batch keys are never inserted in this prefix.
    fn completed_pooled(
        prior: &QsaPrior,
        index: &QsaPromptIndexPrefix<'_>,
        end: usize,
    ) -> Result<Directory<[f32; 128]>> {
        if end / 4 == prior.0.pooled.len() {
            Ok(prior.0.pooled.clone())
        } else if end / 4 == prior.0.pooled.len() + 1 {
            let first = (end / 4 - 1) * 128;
            prior
                .0
                .pooled
                .appended(Rc::new(index.pooled()[first..first + 128].try_into().map_err(|_| Error::InvalidDimension)?))
        } else {
            Err(Error::InvalidPosition)
        }
    }
}
