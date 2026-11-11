//! Fresh-prefill-only authenticated tail coverage. No intermediate draft Ready.
//! Every retired target row is authenticated; only canonical tail cells persist.
use super::{CellPair, DenseKv, Error, MtpSession, Rc, Result, WINDOW};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use crate::qwen_forward::{
    contract::{Dimension, Stage, TokenId},
    moe_weight_cache::MoeWeightCache,
    mtp::{self, MtpFrame, MtpInput},
    session::chunk::{ChunkDraftPublication, QwenChunkTxn},
    session::{QwenSession, TargetStepOrigin},
};
use std::{collections::VecDeque, rc::Weak};

pub(in crate::qwen_forward) struct MtpKvPrefill {
    tokens: Box<[TokenId]>,
    binding: BindingIdentity,
    anchor: TargetStepOrigin,
    epoch: Rc<std::cell::Cell<u64>>,
    generation: u64,
    original_cells: Rc<Vec<Rc<CellPair>>>,
    covered: usize,
    first_needed: usize,
    cells: VecDeque<Rc<CellPair>>,
    last: Option<MtpFrame>,
    complete: bool,
    completed_cells: Option<Rc<Vec<Rc<CellPair>>>>,
}
impl MtpKvPrefill {
    /// Only an actual fresh target/draft and its immutable, validated framed
    /// token slice can start this policy. Resumed generation uses the old path.
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        original: &MtpSession,
        tokens: &[TokenId],
    ) -> Result<Self> {
        Self::admit_tokens(tokens)?;
        binding.mtp_weights().map_err(mtp::binding_error)?.validate_binding(binding).map_err(mtp::binding_error)?;
        let anchor = target.target_origin()?;
        anchor.validate(target)?;
        let mut cells = VecDeque::new();
        cells.try_reserve_exact(WINDOW).map_err(|_| Error::InputAllocation)?;
        let mut retained_tokens = mtp::reserve(tokens.len())?;
        retained_tokens.extend_from_slice(tokens);
        let owner = Self::fresh(binding, anchor, original, retained_tokens.into_boxed_slice(), cells);
        owner.validate_original(binding, original, target)?;
        Ok(owner)
    }
    fn admit_tokens(tokens: &[TokenId]) -> Result<()> {
        if tokens.len() < 2 || tokens.len() as u64 > crate::qwen_forward::contract::serving_cells() {
            return Err(Error::InvalidDimension);
        }
        let vocab = Dimension::new(248320)?;
        for token in tokens {
            if *token != TokenId::new(u64::from(token.get()), vocab)? {
                return Err(Error::InvalidToken);
            }
        }
        Ok(())
    }
    fn fresh(
        binding: &ModelBinding,
        anchor: TargetStepOrigin,
        original: &MtpSession,
        tokens: Box<[TokenId]>,
        cells: VecDeque<Rc<CellPair>>,
    ) -> Self {
        Self {
            first_needed: tokens.len().saturating_sub(WINDOW + 64),
            tokens,
            binding: binding.identity(),
            anchor,
            epoch: Rc::clone(&original.epoch),
            generation: original.epoch.get(),
            original_cells: Rc::clone(&original.kv.cells),
            covered: 0,
            cells,
            last: None,
            complete: false,
            completed_cells: None,
        }
    }
    fn validate_original(&self, binding: &ModelBinding, original: &MtpSession, target: &QwenSession<'_>) -> Result<()> {
        let origin = target.target_origin()?;
        origin.validate(target)?;
        if self.complete
            || self.owner_foreign(binding, original, &origin)
            || self.original_not_fresh(original)
            || self.original_kv_foreign(original)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn owner_foreign(&self, binding: &ModelBinding, original: &MtpSession, origin: &TargetStepOrigin) -> bool {
        !self.binding.matches(&binding.identity())
            || !original.binding.matches(&self.binding)
            || !self.anchor.same_branch(origin)
            || !Rc::ptr_eq(&self.epoch, &original.epoch)
            || self.epoch.get() != self.generation
    }
    fn original_not_fresh(&self, original: &MtpSession) -> bool {
        original.next_position != 0
            || original.kv.next_position != 0
            || original.residual.is_some()
            || original.target_owner.is_some()
    }
    fn original_kv_foreign(&self, original: &MtpSession) -> bool {
        !original.kv.binding.matches(&self.binding)
            || !Rc::ptr_eq(&original.kv.owner, &self.epoch)
            || !Rc::ptr_eq(&original.kv.cells, &self.original_cells)
            || !original.kv.cells.is_empty()
            || original.kv.produced.is_some()
    }
    /// Actual final publication certificate; positions/booleans alone cannot
    /// admit a replacement draft with numerically equal but unrelated cells.
    pub(in crate::qwen_forward) fn validate_ready(
        &self,
        binding: &ModelBinding,
        original: &MtpSession,
        target: &QwenSession<'_>,
        source: &crate::qwen_forward::executor::TargetStepProduct,
    ) -> Result<()> {
        let (token, position, _, origin) = source.mtp_source(binding, target)?;
        let expected = self.ready_expected(position.get(), token)?;
        if self.ready_owner_foreign(binding, original, &origin, expected)
            || self.ready_original_foreign(original, expected)
        {
            return Err(Error::IdentityMismatch);
        }
        Self::validate_ready_frame(original, &origin, expected)
    }
    fn validate_ready_frame(original: &MtpSession, origin: &TargetStepOrigin, expected: usize) -> Result<()> {
        let frame = original.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        original.kv.ring_validate(frame)?;
        if frame.position.get() + 1 != expected as u64
            || !frame.origin.same_branch(origin)
            || original.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&frame.origin))
        {
            return Err(Error::IdentityMismatch);
        }
        mtp::validate_values(original.residual.as_ref().ok_or(Error::IdentityMismatch)?, 10240)
    }
    /// The cell count the finished prompt must have produced, once the source is the prompt's own last token.
    fn ready_expected(&self, position: u64, token: TokenId) -> Result<usize> {
        if position.checked_add(1) != Some(self.tokens.len() as u64) || self.tokens.last().copied() != Some(token) {
            return Err(Error::IdentityMismatch);
        }
        self.tokens.len().checked_sub(1).ok_or(Error::InvalidDimension)
    }
    fn ready_owner_foreign(
        &self,
        binding: &ModelBinding,
        original: &MtpSession,
        origin: &TargetStepOrigin,
        expected: usize,
    ) -> bool {
        !self.complete
            || self.covered < expected
            || !self.binding.matches(&binding.identity())
            || !original.binding.matches(&self.binding)
            || !self.anchor.same_branch(origin)
            || !Rc::ptr_eq(&self.epoch, &original.epoch)
            || self.epoch.get() != self.generation
    }
    fn ready_original_foreign(&self, original: &MtpSession, expected: usize) -> bool {
        original.next_position != expected as u64
            || original.kv.next_position != expected as u64
            || original.kv.cells.len() != expected.min(WINDOW)
            || self.completed_cells.as_ref().is_none_or(|cells| !Rc::ptr_eq(cells, &original.kv.cells))
    }
}

/// Intermediate joint publish advances only the private warming coverage owner.
/// Final joint publish alone installs genuine full-warm KV/residual in draft.
pub(in crate::qwen_forward) struct ReadyMtpKvPrefill<'owner, 'binding> {
    owner: &'owner mut MtpKvPrefill,
    original: &'owner mut MtpSession,
    binding: &'binding ModelBinding,
    start: usize,
    end: usize,
    cells: VecDeque<Rc<CellPair>>,
    last: Option<MtpFrame>,
    full: Option<MtpSession>,
}
impl ChunkDraftPublication for ReadyMtpKvPrefill<'_, '_> {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        self.owner.validate_original(self.binding, self.original, txn.original_session()?)?;
        self.validate_window(txn)?;
        if self.end >= self.owner.tokens.len() - 1 {
            self.validate_final(txn)?;
        } else if self.full.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn publish(self) {
        self.owner.covered = self.end;
        self.owner.cells = self.cells;
        self.owner.last = self.last;
        if self.end >= self.owner.tokens.len() - 1 {
            if let Some(candidate) = self.full {
                self.owner.completed_cells = Some(Rc::clone(&candidate.kv.cells));
                self.original.next_position = candidate.next_position;
                self.original.kv = candidate.kv;
                self.original.residual = candidate.residual;
                self.original.target_owner = candidate.target_owner;
            }
            self.owner.complete = true;
            self.owner.cells.clear();
            self.owner.last = None;
        }
    }
}
#[path = "mtp_state_warming/stage.rs"]
mod stage;
pub(in crate::qwen_forward) use stage::ChunkModel;
#[path = "mtp_state_warming/validate.rs"]
mod validate;
