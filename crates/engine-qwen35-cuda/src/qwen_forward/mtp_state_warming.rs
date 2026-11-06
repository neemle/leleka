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
        if tokens.len() < 2 || tokens.len() as u64 > crate::qwen_forward::contract::serving_cells() {
            return Err(Error::InvalidDimension);
        }
        let vocab = Dimension::new(248320)?;
        for token in tokens {
            if *token != TokenId::new(u64::from(token.get()), vocab)? {
                return Err(Error::InvalidToken);
            }
        }
        binding
            .mtp_weights()
            .map_err(mtp::binding_error)?
            .validate_binding(binding)
            .map_err(mtp::binding_error)?;
        let anchor = target.target_origin()?;
        anchor.validate(target)?;
        let mut cells = VecDeque::new();
        cells
            .try_reserve_exact(WINDOW)
            .map_err(|_| Error::InputAllocation)?;
        let mut retained_tokens = mtp::reserve(tokens.len())?;
        retained_tokens.extend_from_slice(tokens);
        let owner = Self {
            tokens: retained_tokens.into_boxed_slice(),
            binding: binding.identity(),
            anchor,
            epoch: Rc::clone(&original.epoch),
            generation: original.epoch.get(),
            original_cells: Rc::clone(&original.kv.cells),
            covered: 0,
            first_needed: tokens.len().saturating_sub(WINDOW + 64),
            cells,
            last: None,
            complete: false,
            completed_cells: None,
        };
        owner.validate_original(binding, original, target)?;
        Ok(owner)
    }
    fn validate_original(
        &self,
        binding: &ModelBinding,
        original: &MtpSession,
        target: &QwenSession<'_>,
    ) -> Result<()> {
        let origin = target.target_origin()?;
        origin.validate(target)?;
        if self.complete
            || !self.binding.matches(&binding.identity())
            || !original.binding.matches(&self.binding)
            || !self.anchor.same_branch(&origin)
            || !Rc::ptr_eq(&self.epoch, &original.epoch)
            || self.epoch.get() != self.generation
            || original.next_position != 0
            || original.kv.next_position != 0
            || !original.kv.binding.matches(&self.binding)
            || !Rc::ptr_eq(&original.kv.owner, &self.epoch)
            || !Rc::ptr_eq(&original.kv.cells, &self.original_cells)
            || !original.kv.cells.is_empty()
            || original.kv.produced.is_some()
            || original.residual.is_some()
            || original.target_owner.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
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
        if position.get().checked_add(1) != Some(self.tokens.len() as u64)
            || self.tokens.last().copied() != Some(token)
        {
            return Err(Error::IdentityMismatch);
        }
        let expected = self
            .tokens
            .len()
            .checked_sub(1)
            .ok_or(Error::InvalidDimension)?;
        if !self.complete
            || self.covered < expected
            || !self.binding.matches(&binding.identity())
            || !original.binding.matches(&self.binding)
            || !self.anchor.same_branch(&origin)
            || !Rc::ptr_eq(&self.epoch, &original.epoch)
            || self.epoch.get() != self.generation
            || original.next_position != expected as u64
            || original.kv.next_position != expected as u64
            || original.kv.cells.len() != expected.min(WINDOW)
            || self
                .completed_cells
                .as_ref()
                .is_none_or(|cells| !Rc::ptr_eq(cells, &original.kv.cells))
        {
            return Err(Error::IdentityMismatch);
        }
        let frame = original
            .kv
            .produced
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        original.kv.ring_validate(frame)?;
        if frame.position.get() + 1 != expected as u64
            || !frame.origin.same_branch(&origin)
            || original
                .target_owner
                .as_ref()
                .is_none_or(|owner| !owner.same_prefix(&frame.origin))
        {
            return Err(Error::IdentityMismatch);
        }
        mtp::validate_values(
            original.residual.as_ref().ok_or(Error::IdentityMismatch)?,
            10240,
        )
    }
    pub(in crate::qwen_forward) fn stage_chunk<'owner, 'binding>(
        &'owner mut self,
        binding: &'binding ModelBinding,
        original: &'owner mut MtpSession,
        txn: &mut QwenChunkTxn<'_, '_>,
        cache: &MoeWeightCache<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ReadyMtpKvPrefill<'owner, 'binding>> {
        self.validate_original(binding, original, txn.original_session()?)?;
        let start = usize::try_from(txn.start_position()).map_err(|_| Error::Overflow)?;
        let end = usize::try_from(txn.end_position()).map_err(|_| Error::Overflow)?;
        if start != self.covered
            || end > self.tokens.len()
            || end <= start
            || end - start != txn.rows().len()
            || txn.rows().len() > txn.warm_row_limit()
        {
            return Err(Error::IdentityMismatch);
        }
        let mut cells = VecDeque::new();
        cells
            .try_reserve_exact(WINDOW)
            .map_err(|_| Error::InputAllocation)?;
        cells.extend(self.cells.iter().cloned());
        let mut last = self.last.clone();
        let mut full = None;
        let mut rows = mtp::reserve(txn.rows().len())?;
        rows.extend(txn.rows().iter().cloned());
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let global = start.checked_add(index).ok_or(Error::Overflow)?;
            let (token, position, next, _) = txn.validate_row(row)?;
            if position.get() != global as u64
                || token != self.tokens[global]
                || next != self.tokens.get(global + 1).copied()
            {
                return Err(Error::IdentityMismatch);
            }
            if let Some(next) = next {
                let origin = txn.original_session()?.target_origin()?;
                let frame = MtpFrame {
                    binding: self.binding.clone(),
                    token: next,
                    position,
                    origin,
                    epoch: Rc::clone(&self.epoch),
                    generation: self.generation,
                    depth: 0,
                };
                frame.validate(binding, txn.original_session()?)?;
                if global + 2 == self.tokens.len() {
                    // Hydrate only after actual chronological canonical coverage
                    // reaches every cell required by the ordinary prior window.
                    let expected = global.min(WINDOW);
                    if cells.len() != expected
                        || (global > 0
                            && last
                                .as_ref()
                                .is_none_or(|f| f.position.get() + 1 != global as u64))
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    let mut retained = mtp::reserve(expected)?;
                    retained.extend(cells.iter().cloned());
                    let kv = DenseKv {
                        binding: self.binding.clone(),
                        owner: Rc::clone(&self.epoch),
                        next_position: global as u64,
                        cells: Rc::new(retained),
                        produced: last.clone(),
                        parent: Weak::new(),
                    };
                    let mut candidate = MtpSession {
                        binding: original.binding.clone(),
                        epoch: Rc::clone(&original.epoch),
                        next_position: global as u64,
                        kv,
                        residual: None,
                        target_owner: last.as_ref().map(|f| f.origin.clone()),
                        retained: Rc::clone(&original.retained),
                    };
                    txn.with_mtp_row(
                        row,
                        |target, actual_position, actual_next, streams, anchor| {
                            if actual_position != frame.position
                                || actual_next != frame.token
                                || !anchor.same_prefix(&frame.origin)
                            {
                                return Err(Error::IdentityMismatch);
                            }
                            let input =
                                MtpInput::compute(binding, target, frame.clone(), streams, cache)?;
                            mtp::warm_step(binding, target, &mut candidate, input, cache)
                        },
                    )?;
                    full = Some(candidate);
                } else if global >= self.first_needed {
                    let product = mtp::produce_chunk_kv_only(binding, txn, row, &frame, cache)?;
                    let (produced, key, value) =
                        product.consume(binding, txn.original_session()?, &frame)?;
                    super::validate_half(&key)?;
                    super::validate_half(&value)?;
                    if cells.len() == WINDOW {
                        cells.pop_front();
                    }
                    cells.push_back(Rc::new(CellPair { key, value }));
                    last = Some(produced);
                }
            }
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
        }
        let ready = ReadyMtpKvPrefill {
            owner: self,
            original,
            binding,
            start,
            end,
            cells,
            last,
            full,
        };
        ready.validate(txn)?;
        Ok(ready)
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
        self.owner
            .validate_original(self.binding, self.original, txn.original_session()?)?;
        if self.start != self.owner.covered
            || txn.start_position() != self.start as u64
            || txn.end_position() != self.end as u64
            || txn.rows().len() != self.end - self.start
        {
            return Err(Error::IdentityMismatch);
        }
        for (index, row) in txn.rows().iter().enumerate() {
            let global = self.start.checked_add(index).ok_or(Error::Overflow)?;
            let (token, position, next, _) = txn.validate_row(row)?;
            if position.get() != global as u64
                || token != self.owner.tokens[global]
                || next != self.owner.tokens.get(global + 1).copied()
            {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.end >= self.owner.tokens.len() - 1 {
            match (&self.full, self.owner.tokens.len()) {
                (Some(candidate), length) if length > 1 => {
                    let expected = (length - 1) as u64;
                    if candidate.next_position != expected
                        || candidate.kv.next_position != expected
                        || candidate.kv.cells.len() != (length - 1).min(WINDOW)
                        || !Rc::ptr_eq(&candidate.epoch, &self.owner.epoch)
                        || !Rc::ptr_eq(&candidate.kv.owner, &self.owner.epoch)
                        || !candidate.binding.matches(&self.owner.binding)
                        || !candidate.kv.binding.matches(&self.owner.binding)
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    let frame = candidate
                        .kv
                        .produced
                        .as_ref()
                        .ok_or(Error::IdentityMismatch)?;
                    frame.validate(self.binding, txn.original_session()?)?;
                    candidate.kv.ring_validate(frame)?;
                    if frame.position.get() + 1 != expected
                        || !frame
                            .origin
                            .same_prefix(&txn.original_session()?.target_origin()?)
                        || candidate
                            .target_owner
                            .as_ref()
                            .is_none_or(|o| !o.same_prefix(&frame.origin))
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    mtp::validate_values(
                        candidate.residual.as_ref().ok_or(Error::IdentityMismatch)?,
                        10240,
                    )?;
                }
                _ => return Err(Error::IdentityMismatch),
            }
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
