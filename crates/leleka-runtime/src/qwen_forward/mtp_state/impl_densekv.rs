//! Moved out of the parent module by STRA-338: impl DenseKv, fn validate_half.

#[allow(unused_imports)]
use super::*;

impl DenseKv {
    pub(super) fn empty(binding: BindingIdentity, owner: Rc<Cell<u64>>) -> Self {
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
    pub(super) fn ring_lineage(&self, old: &Self, frame: &MtpFrame) -> bool {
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
pub(super) fn validate_half(bytes: &[u8]) -> Result<()> {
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
