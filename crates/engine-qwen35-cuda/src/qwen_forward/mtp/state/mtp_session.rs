//! The draft session `MtpSession`: committed draft K/V, residual and position, and the frames and checkpoints derived
//! from them. Commit publishes only a fully produced pending K/V and residual; restore accepts only checkpoints of
//! this live lineage, including the closed first-seed restore that replaces a repeated warm.

use super::{
    Cell, DenseKv, Dimension, Error, ModelBinding, MtpCheckpoint, MtpFrame, MtpSession, Position, Rc, Result,
    RetainedFirstSeed, TargetStepOrigin, TokenId, WINDOW, first_seed_retained_charge,
};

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
            || self.target_owner.as_ref().is_some_and(|old| !old.same_session(&origin))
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
            || self.target_owner.as_ref().is_some_and(|old| !old.same_session(&frame.origin))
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
            || pending.produced.as_ref().is_none_or(|source| !source.same(frame))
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

    pub(in crate::qwen_forward) fn checkpoint_first_seed(&self, admitted: usize) -> Result<MtpCheckpoint> {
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
        seed: &RetainedFirstSeed,
        original: &mut MtpCheckpoint,
    ) -> Result<()> {
        seed.frame.validate(binding, target)?;
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        self.restore_first_seed_checked(&seed.frame, &seed.checkpoint, original)
    }

    pub(super) fn restore_first_seed_checked(
        &mut self,
        expected: &MtpFrame,
        seed: &MtpCheckpoint,
        original: &mut MtpCheckpoint,
    ) -> Result<()> {
        let generation = self.epoch.get();
        let seed_end = self.authenticate_checkpoints(seed, original, generation)?;
        self.authenticate_lineage(expected, (seed, &*original), seed_end, generation)?;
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
    /// Both checkpoints must belong to this live lineage; returns the end position of the seed.
    fn authenticate_checkpoints(&self, seed: &MtpCheckpoint, original: &MtpCheckpoint, generation: u64) -> Result<u64> {
        let seed_end = original.next_position.checked_add(1).ok_or(Error::Overflow)?;
        for checkpoint in [seed, original] {
            if self.checkpoint_foreign(checkpoint, generation)? {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(seed_end)
    }
    fn checkpoint_foreign(&self, checkpoint: &MtpCheckpoint, generation: u64) -> Result<bool> {
        Ok(self.checkpoint_owner_foreign(checkpoint) || self.checkpoint_state_foreign(checkpoint, generation)?)
    }
    fn checkpoint_owner_foreign(&self, checkpoint: &MtpCheckpoint) -> bool {
        !self.binding.matches(&checkpoint.binding)
            || !self.binding.matches(&checkpoint.kv.binding)
            || !Rc::ptr_eq(&self.epoch, &checkpoint.epoch)
            || !Rc::ptr_eq(&self.epoch, &checkpoint.kv.owner)
            || !Rc::ptr_eq(&self.retained, &checkpoint.retained)
    }
    fn checkpoint_state_foreign(&self, checkpoint: &MtpCheckpoint, generation: u64) -> Result<bool> {
        Ok(checkpoint.generation != generation
            || checkpoint.kv.next_position != checkpoint.next_position
            || checkpoint.next_position > self.next_position
            || checkpoint.kv.cells.len()
                != usize::try_from(checkpoint.next_position).map_err(|_| Error::Overflow)?.min(WINDOW))
    }
    /// The seed frame, the live frame and their parents must form the closed first-seed lineage.
    fn authenticate_lineage(
        &self,
        expected: &MtpFrame,
        (seed, original): (&MtpCheckpoint, &MtpCheckpoint),
        seed_end: u64,
        generation: u64,
    ) -> Result<()> {
        let seed_frame = seed.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        let current = self.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        if seed_frame_foreign(seed, original, expected, (seed_frame, seed_end))
            || self.state_foreign()?
            || self.current_foreign(current, expected, generation)
            || self.lineage_foreign(seed, original, expected)
        {
            return Err(Error::IdentityMismatch);
        }
        // Closed T<=3 verify permits at most one speculative successor after
        // the seed. Authenticate the actual parent, not just equal positions.
        if self.successor_foreign(seed, expected, current, seed_end)? {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn state_foreign(&self) -> Result<bool> {
        Ok(!self.binding.matches(&self.kv.binding)
            || !Rc::ptr_eq(&self.epoch, &self.kv.owner)
            || self.kv.next_position != self.next_position
            || self.kv.cells.len() != usize::try_from(self.next_position).map_err(|_| Error::Overflow)?.min(WINDOW))
    }
    fn current_foreign(&self, current: &MtpFrame, expected: &MtpFrame, generation: u64) -> bool {
        !self.binding.matches(&current.binding)
            || !Rc::ptr_eq(&self.epoch, &current.epoch)
            || current.generation != generation
            || current.position.get().checked_add(1) != Some(self.next_position)
            || !current.origin.same_prefix(&expected.origin)
    }
    fn lineage_foreign(&self, seed: &MtpCheckpoint, original: &MtpCheckpoint, expected: &MtpFrame) -> bool {
        seed.kv.parent.upgrade().is_none_or(|parent| !Rc::ptr_eq(&parent, &original.kv.cells))
            || seed.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&expected.origin))
            || self.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&expected.origin))
            || original.target_owner.as_ref().is_some_and(|owner| !owner.same_session(&expected.origin))
            || self.retained.get() > 5
    }
    fn successor_foreign(
        &self,
        seed: &MtpCheckpoint,
        expected: &MtpFrame,
        current: &MtpFrame,
        seed_end: u64,
    ) -> Result<bool> {
        if self.next_position == seed_end {
            return Ok(self.seed_successor_foreign(seed, expected, current));
        }
        Ok(self.next_position != seed_end.checked_add(1).ok_or(Error::Overflow)?
            || current.depth != 1
            || self.kv.parent.upgrade().is_none_or(|parent| !Rc::ptr_eq(&parent, &seed.kv.cells)))
    }
    fn seed_successor_foreign(&self, seed: &MtpCheckpoint, expected: &MtpFrame, current: &MtpFrame) -> bool {
        !Rc::ptr_eq(&self.kv.cells, &seed.kv.cells)
            || !current.same(expected)
            || self
                .residual
                .as_ref()
                .zip(seed.residual.as_ref())
                .is_none_or(|(active, saved)| !Rc::ptr_eq(active, saved))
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
fn seed_frame_foreign(
    seed: &MtpCheckpoint,
    original: &MtpCheckpoint,
    expected: &MtpFrame,
    (seed_frame, seed_end): (&MtpFrame, u64),
) -> bool {
    seed.next_position != seed_end
        || expected.position.get() != original.next_position
        || expected.depth != 0
        || !seed_frame.same(expected)
}
