//! Immutable dense draft K/V and complete bounded draft checkpoints.
use super::{
    BindingIdentity, Cell, Dimension, Error, ModelBinding, MtpFrame, Position, Rc, Result,
    TargetStepOrigin, TokenId, reserve,
};
use std::rc::Weak;
const WINDOW: usize = 32768;
const HALF_ROW: usize = 1024;
type HalfWindow = (Box<[u8]>, Box<[u8]>);
#[path = "mtp_state_chunk.rs"]
mod chunk;
#[path = "mtp_state_warming.rs"]
mod warming;
pub(in crate::qwen_forward) use warming::{MtpKvPrefill, ReadyMtpKvPrefill};
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use chunk::MtpChunkNumericSnapshot;
pub(in crate::qwen_forward) use chunk::MtpChunkStage;
struct CellPair {
    key: Box<[u8]>,
    value: Box<[u8]>,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct DenseKv {
    binding: BindingIdentity,
    owner: Rc<Cell<u64>>,
    next_position: u64,
    cells: Rc<Vec<Rc<CellPair>>>,
    produced: Option<MtpFrame>,
    // Only the immediate immutable parent; never retains a historical chain.
    parent: Weak<Vec<Rc<CellPair>>>,
}
impl DenseKv {
    fn empty(binding: BindingIdentity, owner: Rc<Cell<u64>>) -> Self {
        Self {
            binding,
            owner,
            next_position: 0,
            cells: Rc::new(Vec::new()),
            produced: None,
            parent: Weak::new(),
        }
    }
    pub(in crate::qwen_forward) fn append(
        &self,
        frame: &MtpFrame,
        key: Box<[u8]>,
        value: Box<[u8]>,
    ) -> Result<Self> {
        if !self.binding.matches(&frame.binding)
            || !Rc::ptr_eq(&self.owner, &frame.epoch)
            || frame.generation != frame.epoch.get()
            || frame.position.get() != self.next_position
            || self.next_position >= crate::qwen_forward::contract::serving_cells()
        {
            return Err(Error::IdentityMismatch);
        }
        validate_half(&key)?;
        validate_half(&value)?;
        let mut cells = reserve((self.cells.len() + 1).min(WINDOW))?;
        let skip = usize::from(self.cells.len() == WINDOW);
        cells.extend(self.cells.iter().skip(skip).cloned());
        cells.push(Rc::new(CellPair { key, value }));
        Ok(Self {
            binding: self.binding.clone(),
            owner: Rc::clone(&self.owner),
            next_position: self.next_position.checked_add(1).ok_or(Error::Overflow)?,
            cells: Rc::new(cells),
            produced: Some(frame.clone()),
            parent: Rc::downgrade(&self.cells),
        })
    }
    // Closed mirror admission. Authoritative append() already validated each
    // immutable cell; reload still calls window() for complete finite validation.
    pub(in crate::qwen_forward) fn ring_validate(&self, frame: &MtpFrame) -> Result<()> {
        if !self.binding.matches(&frame.binding)
            || !Rc::ptr_eq(&self.owner, &frame.epoch)
            || frame.generation != frame.epoch.get()
            || self.next_position != frame.position.get() + 1
            || self.cells.len()
                != usize::try_from(self.next_position)
                    .map_err(|_| Error::Overflow)?
                    .min(WINDOW)
            || self
                .produced
                .as_ref()
                .is_none_or(|source| !source.same(frame))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn ring_same(&self, old: &Self, frame: &MtpFrame) -> Result<bool> {
        self.ring_validate(frame)?;
        Ok(Rc::ptr_eq(&self.cells, &old.cells)
            && self.ring_lineage(old, frame)
            && self.next_position == old.next_position)
    }
    fn ring_lineage(&self, old: &Self, frame: &MtpFrame) -> bool {
        self.binding.matches(&old.binding)
            && Rc::ptr_eq(&self.owner, &old.owner)
            && old.produced.as_ref().is_some_and(|prior| {
                prior.generation == frame.generation && prior.origin.same_branch(&frame.origin)
            })
    }
    pub(in crate::qwen_forward) fn ring_append(
        &self,
        old: &Self,
        frame: &MtpFrame,
    ) -> Result<bool> {
        self.ring_validate(frame)?;
        Ok(self.ring_lineage(old, frame)
            && old.next_position.checked_add(1) == Some(self.next_position)
            && self
                .parent
                .upgrade()
                .is_some_and(|p| Rc::ptr_eq(&p, &old.cells)))
    }
    pub(in crate::qwen_forward) fn ring_last(&self, frame: &MtpFrame) -> Result<(&[u8], &[u8])> {
        self.ring_validate(frame)?;
        let cell = self.cells.last().ok_or(Error::InvalidDimension)?;
        validate_half(&cell.key)?;
        validate_half(&cell.value)?;
        Ok((&cell.key, &cell.value))
    }
    pub(in crate::qwen_forward) fn window(&self, frame: &MtpFrame) -> Result<HalfWindow> {
        if !self.binding.matches(&frame.binding)
            || !Rc::ptr_eq(&self.owner, &frame.epoch)
            || frame.generation != frame.epoch.get()
            || self.next_position != frame.position.get() + 1
            || self.cells.len()
                != usize::try_from(self.next_position)
                    .map_err(|_| Error::Overflow)?
                    .min(WINDOW)
            || self
                .produced
                .as_ref()
                .is_none_or(|source| !source.same(frame))
        {
            return Err(Error::IdentityMismatch);
        }
        let bytes = self
            .cells
            .len()
            .checked_mul(HALF_ROW)
            .ok_or(Error::Overflow)?;
        let mut keys = reserve(bytes)?;
        let mut values = reserve(bytes)?;
        for cell in self.cells.iter() {
            validate_half(&cell.key)?;
            validate_half(&cell.value)?;
            keys.extend_from_slice(&cell.key);
            values.extend_from_slice(&cell.value);
        }
        Ok((keys.into_boxed_slice(), values.into_boxed_slice()))
    }
}
fn validate_half(bytes: &[u8]) -> Result<()> {
    if bytes.len() != HALF_ROW {
        return Err(Error::InvalidDimension);
    }
    if bytes
        .as_chunks::<2>()
        .0
        .iter()
        .any(|b| u16::from_le_bytes(*b) & 0x7c00 == 0x7c00)
    {
        return Err(Error::NonFinite);
    }
    Ok(())
}
pub(in crate::qwen_forward) struct MtpSession {
    binding: BindingIdentity,
    epoch: Rc<Cell<u64>>,
    next_position: u64,
    kv: DenseKv,
    residual: Option<Rc<Box<[f32]>>>,
    target_owner: Option<TargetStepOrigin>,
    retained: Rc<Cell<usize>>,
}
impl MtpSession {
    pub(in crate::qwen_forward) fn new(binding: &ModelBinding) -> Result<Self> {
        binding
            .mtp_weights()
            .map_err(super::binding_error)?
            .validate_binding(binding)
            .map_err(super::binding_error)?;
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
    fn validate_frame(&self, frame: &MtpFrame) -> Result<()> {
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
        super::validate_values(&residual, 10240)?;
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

    fn restore_first_seed_checked(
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
        super::validate_values(seed.residual.as_ref().ok_or(Error::IdentityMismatch)?, 10240)?;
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
/// Test-only complete active immutable draft payload, never a restore capability.
/// Semantic ownership is checked before capture, not compared as raw Rc addresses.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) struct PrefixDraftSnapshot {
    binding: BindingIdentity,
    next_position: u64,
    last_frame_position: u64,
    last_frame_token: u32,
    last_frame_depth: u8,
    keys: Box<[u8]>,
    values: Box<[u8]>,
    residual: Box<[u32]>,
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl PrefixDraftSnapshot {
    pub(crate) fn has_prefix(&self, next_position: u64, last_frame_token: u32) -> bool {
        self.next_position == next_position
            && self.last_frame_position.checked_add(1) == Some(next_position)
            && self.last_frame_token == last_frame_token
            && self.last_frame_depth == 0
    }
    pub(crate) fn numeric_eq(&self, other: &Self) -> bool {
        self.binding.matches(&other.binding)
            && self.next_position == other.next_position
            && self.last_frame_position == other.last_frame_position
            && self.last_frame_token == other.last_frame_token
            && self.last_frame_depth == other.last_frame_depth
            && self.keys == other.keys
            && self.values == other.values
            && self.residual == other.residual
    }
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        std::mem::size_of::<Self>()
            .checked_add(self.keys.len())?
            .checked_add(self.values.len())?
            .checked_add(self.residual.len().checked_mul(4)?)
    }
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MtpSession {
    pub(in crate::qwen_forward) fn test_prefix_snapshot(
        &self,
        binding: &ModelBinding,
        current: &MtpFrame,
    ) -> Result<PrefixDraftSnapshot> {
        self.validate_frame(current)?;
        if !self.binding.matches(&binding.identity())
            || !self.kv.binding.matches(&self.binding)
            || !Rc::ptr_eq(&self.kv.owner, &self.epoch)
            || self.kv.next_position != self.next_position
            || self.next_position == 0
            || self.next_position > crate::qwen_forward::contract::serving_cells()
            || self
                .target_owner
                .as_ref()
                .is_none_or(|old| !old.same_session(&current.origin))
        {
            return Err(Error::IdentityMismatch);
        }
        let produced = self.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        if !produced.binding.matches(&self.binding)
            || !Rc::ptr_eq(&produced.epoch, &self.epoch)
            || produced.generation != self.epoch.get()
            || !produced.origin.same_session(&current.origin)
            || produced.position.get().checked_add(1) != Some(self.next_position)
            || produced.depth != 0
        {
            return Err(Error::IdentityMismatch);
        }
        // This window validates every actual immutable FP16 cell and complete extent.
        let (keys, values) = self.kv.window(produced)?;
        let residual = self.residual.as_ref().ok_or(Error::IdentityMismatch)?;
        super::validate_values(residual, 10240)?;
        Ok(PrefixDraftSnapshot {
            binding: self.binding.clone(),
            next_position: self.next_position,
            last_frame_position: produced.position.get(),
            last_frame_token: produced.token.get(),
            last_frame_depth: produced.depth,
            keys,
            values,
            residual: residual.iter().map(|value| value.to_bits()).collect(),
        })
    }
}

fn first_seed_retained_charge(cells: usize) -> Result<usize> {
    cells.checked_mul(std::mem::size_of::<Rc<CellPair>>())
        .and_then(|n| n.checked_add(10240 * 4 + 2 * HALF_ROW))
        .and_then(|n| n.checked_add(std::mem::size_of::<MtpCheckpoint>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<MtpFrame>() + 1024))
        .ok_or(Error::Overflow)
}

pub(in crate::qwen_forward) struct MtpCheckpoint {
    binding: BindingIdentity,
    epoch: Rc<Cell<u64>>,
    generation: u64,
    next_position: u64,
    kv: DenseKv,
    residual: Option<Rc<Box<[f32]>>>,
    target_owner: Option<TargetStepOrigin>,
    retained: Rc<Cell<usize>>,
}
impl Drop for MtpCheckpoint {
    fn drop(&mut self) {
        self.retained.set(self.retained.get() - 1);
    }
}

#[cfg(test)]
#[path = "mtp_state/tests.rs"]
mod tests;
