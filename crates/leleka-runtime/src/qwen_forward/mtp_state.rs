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
mod tests {
    use super::*;
    use crate::qwen_forward::session::QwenSession;
    fn draft() -> (MtpSession, MtpFrame) {
        let binding = BindingIdentity::test_identity();
        let target = QwenSession::test_session(binding.clone());
        let epoch = Rc::new(Cell::new(0));
        let frame = MtpFrame {
            binding: binding.clone(),
            token: TokenId::new(1, Dimension::new(248320).unwrap()).unwrap(),
            position: Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
            origin: target.target_origin().unwrap(),
            epoch: Rc::clone(&epoch),
            generation: 0,
            depth: 0,
        };
        let draft = MtpSession {
            binding: binding.clone(),
            epoch: Rc::clone(&epoch),
            next_position: 0,
            kv: DenseKv::empty(binding, epoch),
            residual: None,
            target_owner: None,
            retained: Rc::new(Cell::new(0)),
        };
        (draft, frame)
    }
    fn pending(draft: &MtpSession, frame: &MtpFrame) -> DenseKv {
        draft
            .kv
            .append(
                frame,
                vec![0; HALF_ROW].into_boxed_slice(),
                vec![0; HALF_ROW].into_boxed_slice(),
            )
            .unwrap()
    }
    // Metadata/lineage tests only: these synthetic sessions do not certify a
    // real target producer, CUDA completion or numerical model equivalence.
    #[test]
    fn first_seed_restore_keeps_real_snapshot_and_original_rollback() {
        for extra_prediction in [false, true] {
            let (mut draft, frame) = draft();
            let mut original = draft.checkpoint().unwrap();
            let initial_cells = Rc::clone(&original.kv.cells);
            let admitted = draft.first_seed_host_charge().unwrap();
            let first = pending(&draft, &frame);
            draft.commit(&frame, first, vec![1.0; 10240].into_boxed_slice()).unwrap();
            let seed = draft.checkpoint_first_seed(admitted).unwrap();
            let seed_cells = Rc::clone(&seed.kv.cells);
            let seed_residual = Rc::clone(seed.residual.as_ref().unwrap());
            if extra_prediction {
                let mut next = frame.clone();
                next.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
                next.depth = 1;
                let tail = pending(&draft, &next);
                draft.commit(&next, tail, vec![2.0; 10240].into_boxed_slice()).unwrap();
            }
            draft.restore_first_seed_checked(&frame, &seed, &mut original).unwrap();
            assert_eq!(draft.next_position, 1);
            assert_eq!(draft.epoch.get(), 1);
            assert_eq!(original.generation, 1);
            assert!(Rc::ptr_eq(&draft.kv.cells, &seed_cells));
            assert!(Rc::ptr_eq(draft.residual.as_ref().unwrap(), &seed_residual));
            let mut restored_frame = frame.clone();
            restored_frame.generation = 1;
            assert!(draft.kv.ring_validate(&restored_frame).is_ok());
            let (keys, values) = draft.kv.window(&restored_frame).unwrap();
            assert_eq!(keys.as_ref(), &[0; HALF_ROW]);
            assert_eq!(values.as_ref(), &[0; HALF_ROW]);
            assert_eq!(draft.kv.produced.as_ref().unwrap().token, frame.token);
            // Seed/other old snapshots remain stale; only coupled original is reminted.
            assert_eq!(draft.restore(&seed), Err(Error::IdentityMismatch));
            draft.restore(&original).unwrap();
            assert_eq!(draft.next_position, 0);
            assert!(Rc::ptr_eq(&draft.kv.cells, &initial_cells));
            assert!(draft.residual.is_none());
            assert!(draft.target_owner.is_none());
            drop(seed);
            drop(original);
            assert_eq!(draft.retained.get(), 0);
        }
    }

    #[test]
    fn first_seed_coupled_refusal_never_remints_or_mutates() {
        for fault in 0..11 {
            let (mut draft, frame) = draft();
            let mut original = draft.checkpoint().unwrap();
            let first = pending(&draft, &frame);
            draft.commit(&frame, first, vec![0.0; 10240].into_boxed_slice()).unwrap();
            let mut seed = draft.checkpoint().unwrap();
            let real_retained = Rc::clone(&seed.retained);
            let mut expected = frame.clone();
            match fault {
                0 => original.generation = 1,
                1 => seed.retained = Rc::new(Cell::new(1)),
                2 => seed.kv.parent = Weak::new(),
                3 => expected.token = TokenId::new(2, Dimension::new(248320).unwrap()).unwrap(),
                4 => original.binding = BindingIdentity::test_identity(),
                5 => seed.next_position = 2,
                6 => {
                    let unrelated = pending(&MtpSession {
                        binding: draft.binding.clone(), epoch: Rc::clone(&draft.epoch),
                        next_position: 0, kv: original.kv.clone(), residual: None,
                        target_owner: None, retained: Rc::clone(&draft.retained),
                    }, &frame);
                    draft.kv = unrelated;
                }
                7 => {
                    draft.epoch.set(u64::MAX);
                    original.generation = u64::MAX;
                    seed.generation = u64::MAX;
                    expected.generation = u64::MAX;
                    seed.kv.produced.as_mut().unwrap().generation = u64::MAX;
                    draft.kv.produced.as_mut().unwrap().generation = u64::MAX;
                }
                8 => seed.epoch = Rc::new(Cell::new(0)),
                9 => expected.origin = QwenSession::test_session(frame.binding.clone()).target_origin().unwrap(),
                10 => {
                    let mut invalid = vec![0.0; 10240];
                    invalid[10239] = f32::NAN;
                    seed.residual = Some(Rc::new(invalid.into_boxed_slice()));
                    draft.residual = seed.residual.clone();
                }
                _ => unreachable!(),
            }
            let cells = Rc::clone(&draft.kv.cells);
            let residual = Rc::clone(draft.residual.as_ref().unwrap());
            let generation = draft.epoch.get();
            let original_generation = original.generation;
            let result = draft.restore_first_seed_checked(&expected, &seed, &mut original);
            let expected_error = match fault {
                7 => Error::Overflow,
                10 => Error::NonFinite,
                _ => Error::IdentityMismatch,
            };
            assert_eq!(result, Err(expected_error));
            assert_eq!(draft.epoch.get(), generation);
            assert_eq!(original.generation, original_generation);
            assert_eq!(draft.next_position, 1);
            assert!(Rc::ptr_eq(&draft.kv.cells, &cells));
            assert!(Rc::ptr_eq(draft.residual.as_ref().unwrap(), &residual));
            seed.retained = real_retained;
        }
    }

    #[test]
    fn first_seed_actual_capacity_and_existing_five_checkpoint_cap() {
        let (mut draft, frame) = draft();
        let admitted = draft.first_seed_host_charge().unwrap();
        let first = pending(&draft, &frame);
        draft.commit(&frame, first, vec![0.0; 10240].into_boxed_slice()).unwrap();
        let actual = first_seed_retained_charge(draft.kv.cells.capacity()).unwrap();
        assert!(actual <= admitted);
        assert!(matches!(draft.checkpoint_first_seed(actual - 1), Err(Error::InputAllocation)));
        assert_eq!(draft.retained.get(), 0);
        let mut retained = Vec::new();
        for _ in 0..5 { retained.push(draft.checkpoint_first_seed(actual).unwrap()); }
        assert!(matches!(draft.checkpoint_first_seed(actual), Err(Error::InputAllocation)));
        assert_eq!(draft.retained.get(), 5);
        drop(retained);
        assert_eq!(draft.retained.get(), 0);
        assert_eq!(first_seed_retained_charge(usize::MAX), Err(Error::Overflow));
    }

    #[test]
    fn ring_requires_exact_parent_epoch_and_branch() {
        let (mut draft, frame) = draft();
        let first = pending(&draft, &frame);
        assert!(first.ring_same(&first.clone(), &frame).unwrap());
        draft
            .commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice())
            .unwrap();
        let mut next_frame = frame.clone();
        next_frame.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
        let next = pending(&draft, &next_frame);
        assert!(next.ring_append(&first, &next_frame).unwrap());
        let branch = pending(&draft, &next_frame);
        assert!(!branch.ring_same(&next, &next_frame).unwrap());
        assert!(!branch.ring_append(&next, &next_frame).unwrap());
        let mut unrelated = first.clone();
        unrelated.owner = Rc::new(Cell::new(0));
        assert!(!next.ring_append(&unrelated, &next_frame).unwrap());
        draft.epoch.set(1);
        assert_eq!(
            next.ring_validate(&next_frame),
            Err(Error::IdentityMismatch)
        );
        next_frame.generation = 1;
        assert_eq!(
            next.ring_validate(&next_frame),
            Err(Error::IdentityMismatch)
        );
    }
    #[test]
    fn ring_restore_requires_reload_for_old_numerical_mirror() {
        let (mut draft, frame) = draft();
        let first = pending(&draft, &frame);
        draft
            .commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice())
            .unwrap();
        let checkpoint = draft.checkpoint().unwrap();
        let mut next_frame = frame.clone();
        next_frame.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
        let second = pending(&draft, &next_frame);
        draft
            .commit(&next_frame, second, vec![0.0; 10240].into_boxed_slice())
            .unwrap();
        draft.restore(&checkpoint).unwrap();
        next_frame.generation = draft.epoch.get();
        let restored = pending(&draft, &next_frame);
        assert!(restored.ring_validate(&next_frame).is_ok());
        assert!(!restored.ring_append(&first, &next_frame).unwrap());
        assert!(!restored.ring_same(&first, &next_frame).unwrap());
    }
    #[test]
    fn ring_parent_is_weak_and_half_cell_refuses_nonfinite() {
        let (draft, frame) = draft();
        let initial = Rc::downgrade(&draft.kv.cells);
        let first = pending(&draft, &frame);
        assert!(first.parent.upgrade().is_some());
        drop(draft);
        assert!(initial.upgrade().is_none());
        assert!(first.parent.upgrade().is_none());
        let mut bad = vec![0_u8; HALF_ROW];
        bad[1] = 0x7c;
        assert_eq!(validate_half(&bad), Err(Error::NonFinite));
    }
    #[test]
    fn mtp_new_pending_token_epoch_and_residual_refuse_atomically() {
        let (mut draft, frame) = draft();
        let stale = pending(&draft, &frame);
        let mut wrong = frame.clone();
        wrong.token = TokenId::new(2, Dimension::new(248320).unwrap()).unwrap();
        assert_eq!(
            draft.commit(&wrong, stale.clone(), vec![0.0; 10240].into_boxed_slice()),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(draft.next_position, 0);
        let initial = draft.checkpoint().unwrap();
        draft.restore(&initial).unwrap();
        wrong.generation = 1;
        assert_eq!(
            draft.commit(&wrong, stale, vec![0.0; 10240].into_boxed_slice()),
            Err(Error::IdentityMismatch)
        );
        let fresh = pending(&draft, &wrong);
        let mut invalid = vec![0.0; 10240];
        invalid[10239] = f32::NAN;
        assert_eq!(
            draft.commit(&wrong, fresh.clone(), invalid.into_boxed_slice()),
            Err(Error::NonFinite)
        );
        assert_eq!(draft.next_position, 0);
        assert!(draft.residual.is_none());
        draft
            .commit(&wrong, fresh, vec![0.0; 10240].into_boxed_slice())
            .unwrap();
        assert_eq!(draft.next_position, 1);
        assert_eq!(draft.residual.as_ref().unwrap().len(), 10240);
    }
    #[test]
    fn mtp_new_checkpoint_cap_and_current_target_prefix() {
        let (draft, frame) = draft();
        let identity = frame.binding.clone();
        let mut target = QwenSession::test_session(identity);
        let mut other = frame.clone();
        other.origin = target.target_origin().unwrap();
        assert!(!other.same(&frame));
        let prior = target.checkpoint().unwrap();
        let old = other.clone();
        target.restore_checkpoint(&prior).unwrap();
        other.origin = target.target_origin().unwrap();
        assert!(!other.same(&old));
        let mut retained = Vec::new();
        for _ in 0..5 {
            retained.push(draft.checkpoint().unwrap());
        }
        assert!(matches!(draft.checkpoint(), Err(Error::InputAllocation)));
        retained.pop();
        assert!(draft.checkpoint().is_ok());
    }
}
