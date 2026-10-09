//! Immutable dense draft K/V and complete bounded draft checkpoints.
use super::{
    BindingIdentity, Cell, Dimension, Error, ModelBinding, MtpFrame, Position, Rc, Result,
    TargetStepOrigin, TokenId, reserve,
};
const WINDOW: usize = 32768;
const HALF_ROW: usize = 1024;
type HalfWindow = (Box<[u8]>, Box<[u8]>);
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
}
impl DenseKv {
    fn empty(binding: BindingIdentity, owner: Rc<Cell<u64>>) -> Self {
        Self {
            binding,
            owner,
            next_position: 0,
            cells: Rc::new(Vec::new()),
            produced: None,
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
            || self.next_position >= 262144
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
        })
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
            position: Position::new(0, Dimension::new(262144).unwrap()).unwrap(),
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
