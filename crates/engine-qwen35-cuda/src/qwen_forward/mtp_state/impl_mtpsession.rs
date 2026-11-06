//! Moved out of the parent module by STRA-338: impl MtpSession.

#[allow(unused_imports)]
use super::*;

impl MtpSession {
    pub(in crate::qwen_forward) fn new(binding: &ModelBinding) -> Result<Self> {
        binding
            .mtp_weights()
            .map_err(super::super::binding_error)?
            .validate_binding(binding)
            .map_err(super::super::binding_error)?;
        let identity = binding.identity();
        let epoch = Rc::new(Cell::new(0));
        Ok(Self {
            binding: identity.clone(),
            kv: DenseKv::empty(identity, Rc::clone(&epoch)),
            epoch,
            next_position: 0,
            residual: None,
            target_owner: None,
            retained: Rc::new(Cell::new(0)),
        })
    }
    pub(in crate::qwen_forward) fn frame(
        &self,
        binding: &ModelBinding,
        position: Position,
        token: TokenId,
        origin: TargetStepOrigin,
    ) -> Result<MtpFrame> {
        if !self.binding.matches(&binding.identity())
            || position.get() != self.next_position
            || self
                .target_owner
                .as_ref()
                .is_some_and(|old| !old.same_session(&origin))
            || token != TokenId::new(u64::from(token.get()), Dimension::new(248320)?)?
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(MtpFrame {
            binding: self.binding.clone(),
            token,
            position,
            origin,
            epoch: Rc::clone(&self.epoch),
            generation: self.epoch.get(),
            depth: 0,
        })
    }
    pub(in crate::qwen_forward) fn prior(&self, frame: &MtpFrame) -> Result<&DenseKv> {
        self.validate_frame(frame)?;
        Ok(&self.kv)
    }
    pub(super) fn validate_frame(&self, frame: &MtpFrame) -> Result<()> {
        if !self.binding.matches(&frame.binding)
            || !Rc::ptr_eq(&self.epoch, &frame.epoch)
            || self.epoch.get() != frame.generation
            || self.next_position != frame.position.get()
            || self
                .target_owner
                .as_ref()
                .is_some_and(|old| !old.same_session(&frame.origin))
        {
            Err(Error::IdentityMismatch)
        } else {
            Ok(())
        }
    }
    /// Publish only a fully produced pending KV/residual; failure leaves all
    /// committed draft fields unchanged. Target context validation is external.
    pub(in crate::qwen_forward) fn commit(
        &mut self,
        frame: &MtpFrame,
        pending: DenseKv,
        residual: Box<[f32]>,
    ) -> Result<()> {
        self.validate_frame(frame)?;
        if !self.binding.matches(&pending.binding)
            || !Rc::ptr_eq(&self.epoch, &pending.owner)
            || pending.next_position != self.next_position + 1
            || pending
                .produced
                .as_ref()
                .is_none_or(|source| !source.same(frame))
        {
            return Err(Error::IdentityMismatch);
        }
        super::super::validate_values(&residual, 10240)?;
        self.next_position = pending.next_position;
        self.kv = pending;
        self.residual = Some(Rc::new(residual));
        self.target_owner = Some(frame.origin.clone());
        Ok(())
    }
    pub(in crate::qwen_forward) fn checkpoint(&self) -> Result<MtpCheckpoint> {
        let count = self.retained.get();
        if count >= 5 {
            return Err(Error::InputAllocation);
        }
        self.retained.set(count + 1);
        Ok(MtpCheckpoint {
            binding: self.binding.clone(),
            epoch: Rc::clone(&self.epoch),
            generation: self.epoch.get(),
            next_position: self.next_position,
            kv: self.kv.clone(),
            residual: self.residual.clone(),
            target_owner: self.target_owner.clone(),
            retained: Rc::clone(&self.retained),
        })
    }
    /// Extra live seed vector/residual, frame/checkpoint and allocator metadata.
    /// Immutable prior cells are shared, never charged as released capacity.
    pub(in crate::qwen_forward) fn first_seed_host_charge(&self) -> Result<usize> {
        let cells = self.kv.cells.len().checked_add(1).ok_or(Error::Overflow)?.min(WINDOW);
        first_seed_retained_charge(cells)
    }

    pub(in crate::qwen_forward) fn checkpoint_first_seed(
        &self,
        admitted: usize,
    ) -> Result<MtpCheckpoint> {
        // try_reserve_exact may receive greater allocator capacity. Admit its
        // actual live pointer vector before retaining it across later drafts.
        if first_seed_retained_charge(self.kv.cells.capacity())? > admitted {
            return Err(Error::InputAllocation);
        }
        self.checkpoint()
    }

    /// Only the actual first full producer checkpoint can replace its repeated
    /// warm. Validate BOTH snapshots and their live lineage before epoch mutation.
    pub(in crate::qwen_forward) fn restore_first_seed(
        &mut self,
        binding: &ModelBinding,
        target: &crate::qwen_forward::session::QwenSession<'_>,
        expected: &MtpFrame,
        seed: &MtpCheckpoint,
        original: &mut MtpCheckpoint,
    ) -> Result<()> {
        expected.validate(binding, target)?;
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        self.restore_first_seed_checked(expected, seed, original)
    }

    pub(super) fn restore_first_seed_checked(
        &mut self,
        expected: &MtpFrame,
        seed: &MtpCheckpoint,
        original: &mut MtpCheckpoint,
    ) -> Result<()> {
        let generation = self.epoch.get();
        let seed_end = original.next_position.checked_add(1).ok_or(Error::Overflow)?;
        for checkpoint in [seed, &*original] {
            if !self.binding.matches(&checkpoint.binding)
                || !self.binding.matches(&checkpoint.kv.binding)
                || !Rc::ptr_eq(&self.epoch, &checkpoint.epoch)
                || !Rc::ptr_eq(&self.epoch, &checkpoint.kv.owner)
                || !Rc::ptr_eq(&self.retained, &checkpoint.retained)
                || checkpoint.generation != generation
                || checkpoint.kv.next_position != checkpoint.next_position
                || checkpoint.next_position > self.next_position
                || checkpoint.kv.cells.len() != usize::try_from(checkpoint.next_position)
                    .map_err(|_| Error::Overflow)?.min(WINDOW)
            {
                return Err(Error::IdentityMismatch);
            }
        }
        let seed_frame = seed.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        let current = self.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        if seed.next_position != seed_end
            || expected.position.get() != original.next_position
            || expected.depth != 0
            || !seed_frame.same(expected)
            || !self.binding.matches(&self.kv.binding)
            || !Rc::ptr_eq(&self.epoch, &self.kv.owner)
            || self.kv.next_position != self.next_position
            || self.kv.cells.len() != usize::try_from(self.next_position)
                .map_err(|_| Error::Overflow)?.min(WINDOW)
            || !self.binding.matches(&current.binding)
            || !Rc::ptr_eq(&self.epoch, &current.epoch)
            || current.generation != generation
            || current.position.get().checked_add(1) != Some(self.next_position)
            || !current.origin.same_prefix(&expected.origin)
            || seed.kv.parent.upgrade().is_none_or(|parent| !Rc::ptr_eq(&parent, &original.kv.cells))
            || seed.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&expected.origin))
            || self.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&expected.origin))
            || original.target_owner.as_ref().is_some_and(|owner| !owner.same_session(&expected.origin))
            || self.retained.get() > 5
        {
            return Err(Error::IdentityMismatch);
        }
        // Closed T<=3 verify permits at most one speculative successor after
        // the seed. Authenticate the actual parent, not just equal positions.
        if self.next_position == seed_end {
            if !Rc::ptr_eq(&self.kv.cells, &seed.kv.cells)
                || !current.same(expected)
                || self.residual.as_ref().zip(seed.residual.as_ref())
                    .is_none_or(|(active, saved)| !Rc::ptr_eq(active, saved))
            {
                return Err(Error::IdentityMismatch);
            }
        } else if self.next_position != seed_end.checked_add(1).ok_or(Error::Overflow)?
            || current.depth != 1
            || self.kv.parent.upgrade().is_none_or(|parent| !Rc::ptr_eq(&parent, &seed.kv.cells))
        {
            return Err(Error::IdentityMismatch);
        }
        super::super::validate_values(seed.residual.as_ref().ok_or(Error::IdentityMismatch)?, 10240)?;
        // Prepare the same authenticated seed frame under the checked next
        // epoch BEFORE mutation. Only its generation changes; all numerical
        // owners, token/position/depth and authentic target origin are identical.
        let next_generation = generation.checked_add(1).ok_or(Error::Overflow)?;
        let mut restored_kv = seed.kv.clone();
        restored_kv.produced.as_mut().ok_or(Error::IdentityMismatch)?.generation = next_generation;
        // Standard restore stays unchanged. Only this coupled genuine original
        // rollback is re-authorized; other checkpoints remain stale.
        self.restore(seed)?;
        self.kv = restored_kv;
        original.generation = next_generation;
        Ok(())
    }

    pub(in crate::qwen_forward) fn restore(&mut self, checkpoint: &MtpCheckpoint) -> Result<()> {
        if !self.binding.matches(&checkpoint.binding)
            || !Rc::ptr_eq(&self.epoch, &checkpoint.epoch)
            || self.epoch.get() != checkpoint.generation
            || checkpoint.next_position > self.next_position
        {
            return Err(Error::IdentityMismatch);
        }
        let generation = self.epoch.get().checked_add(1).ok_or(Error::Overflow)?;
        self.epoch.set(generation);
        self.next_position = checkpoint.next_position;
        self.kv = checkpoint.kv.clone();
        self.residual = checkpoint.residual.clone();
        self.target_owner = checkpoint.target_owner.clone();
        Ok(())
    }
}
