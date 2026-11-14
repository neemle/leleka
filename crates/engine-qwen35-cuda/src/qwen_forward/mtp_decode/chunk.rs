//! Real ordered MTP warm edges with a jointly published target chunk.
use super::{Error, ModelBinding, MoeWeightCache, MtpDecoder, Result, mtp, reserve};
use crate::qwen_forward::{
    mtp::MtpChunkStage,
    session::chunk::{ChunkDraftPublication, QwenChunkTxn},
};

/// No constructor outside this module. It exclusively borrows the live draft,
/// retains the actual computed private branch, and can only be published by
/// the target transaction after every validation and CUDA completion passes.
pub(in crate::qwen_forward) struct ReadyMtpChunk<'draft, 'binding> {
    stage: MtpChunkStage<'draft>,
    binding: &'binding ModelBinding,
    start: u64,
    end: u64,
    draft_end: u64,
    warmed: usize,
}

/// Closed union for the one explicit candidate executor. Both arms use the
/// original target transaction's validation/completion/joint publication.
pub(in crate::qwen_forward) enum ReadyMtpPrefill<'draft, 'binding> {
    Full(ReadyMtpChunk<'draft, 'binding>),
    Kv(mtp::ReadyMtpKvPrefill<'draft, 'binding>),
}
impl ChunkDraftPublication for ReadyMtpPrefill<'_, '_> {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        match self {
            Self::Full(ready) => ready.validate(txn),
            Self::Kv(ready) => ready.validate(txn),
        }
    }
    fn publish(self) {
        match self {
            Self::Full(ready) => ready.publish(),
            Self::Kv(ready) => ready.publish(),
        }
    }
}

impl MtpDecoder {
    pub(in crate::qwen_forward) fn stage_owned_prefill_chunk<'draft, 'binding>(
        &'draft mut self,
        binding: &'binding ModelBinding,
        txn: &mut QwenChunkTxn<'_, '_>,
        cache: &MoeWeightCache<'_>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<ReadyMtpPrefill<'draft, 'binding>> {
        if self.kv_prefill.is_none() {
            return self.stage_prefill_chunk(binding, txn, cache, cancelled).map(ReadyMtpPrefill::Full);
        }
        self.kv_prefill
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .stage_chunk(mtp::ChunkModel { binding, cache }, &mut self.draft, txn, cancelled)
            .map(ReadyMtpPrefill::Kv)
    }
}

/// The chunk's span and a private copy of its sealed rows; a chunk of an unsupported width is refused.
fn snapshot_rows(
    txn: &QwenChunkTxn<'_, '_>,
) -> Result<(u64, u64, Vec<crate::qwen_forward::session::chunk::ChunkRowResidual>)> {
    let start = txn.start_position();
    let end = txn.end_position();
    let count = end.checked_sub(start).ok_or(Error::InvalidPosition)?;
    if !(1..=txn.warm_row_limit() as u64).contains(&count) || txn.rows().len() as u64 != count {
        return Err(Error::IdentityMismatch);
    }
    let mut rows = reserve(txn.rows().len())?;
    rows.extend(txn.rows().iter().cloned());
    Ok((start, end, rows))
}
fn check_cancelled(cancelled: &mut impl FnMut() -> bool) -> Result<()> {
    if cancelled() { Err(Error::Unsupported(super::super::contract::Stage::Executor)) } else { Ok(()) }
}
/// The sealed rows of one chunk that warm the draft: where they start and the binding and cache they are warmed from.
struct RowWarmup<'a, 'c> {
    binding: &'a ModelBinding,
    cache: &'a MoeWeightCache<'c>,
    start: u64,
    rows: &'a [crate::qwen_forward::session::chunk::ChunkRowResidual],
}
impl RowWarmup<'_, '_> {
    /// Warms the draft with every row that has a known next token; only the final row may lack one.
    fn run(
        &self,
        txn: &mut QwenChunkTxn<'_, '_>,
        stage: &mut mtp::MtpChunkStage<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<usize> {
        let mut warmed = 0;
        for (index, row) in self.rows.iter().enumerate() {
            check_cancelled(cancelled)?;
            let (_, position, next, _) = txn.validate_row(row)?;
            if position.get() != self.start.checked_add(index as u64).ok_or(Error::Overflow)? {
                return Err(Error::IdentityMismatch);
            }
            if next.is_none() {
                if index + 1 != self.rows.len() {
                    return Err(Error::IdentityMismatch);
                }
                continue;
            }
            mtp::warm_chunk_row(self.binding, txn, row, stage, self.cache)?;
            check_cancelled(cancelled)?;
            warmed += 1;
        }
        Ok(warmed)
    }
}

impl MtpDecoder {
    pub(in crate::qwen_forward) fn stage_prefill_chunk<'draft, 'binding>(
        &'draft mut self,
        binding: &'binding ModelBinding,
        txn: &mut QwenChunkTxn<'_, '_>,
        cache: &MoeWeightCache<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ReadyMtpChunk<'draft, 'binding>> {
        let (start, end, rows) = snapshot_rows(txn)?;
        let mut stage = self.draft.stage_chunk(binding, txn)?;
        let warmed = RowWarmup { binding, cache, start, rows: &rows }.run(txn, &mut stage, &mut cancelled)?;
        let draft_end = start.checked_add(warmed as u64).ok_or(Error::Overflow)?;
        if cancelled() {
            return Err(Error::Unsupported(super::super::contract::Stage::Executor));
        }
        let ready = ReadyMtpChunk { stage, binding, start, end, draft_end, warmed };
        ready.validate(txn)?;
        Ok(ready)
    }
}

impl ReadyMtpChunk<'_, '_> {
    fn matches_span(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<bool> {
        Ok(txn.start_position() == self.start
            && txn.end_position() == self.end
            && !txn.rows().is_empty()
            && txn.rows().len() as u64 == self.end.checked_sub(self.start).ok_or(Error::Overflow)?)
    }
    /// The rows with a known next token; only the final row may lack one, each at its chunk position.
    fn count_warmed(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<usize> {
        let mut warmed = 0;
        for (index, row) in txn.rows().iter().enumerate() {
            let (_, position, next, _) = txn.validate_row(row)?;
            if position.get() != self.start.checked_add(index as u64).ok_or(Error::Overflow)? {
                return Err(Error::IdentityMismatch);
            }
            match next {
                Some(_) => warmed += 1,
                None if index + 1 == txn.rows().len() => {}
                None => return Err(Error::IdentityMismatch),
            }
        }
        Ok(warmed)
    }
}

impl ChunkDraftPublication for ReadyMtpChunk<'_, '_> {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        if !self.matches_span(txn)? {
            return Err(Error::IdentityMismatch);
        }
        let warmed = self.count_warmed(txn)?;
        if warmed != self.warmed || self.start.checked_add(warmed as u64) != Some(self.draft_end) {
            return Err(Error::IdentityMismatch);
        }
        self.stage.validate_completed(self.binding, txn.original_session()?, self.draft_end)
    }
    fn publish(self) {
        self.stage.publish();
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MtpDecoder {
    pub(in crate::qwen_forward) fn test_chunk_snapshot(&self) -> mtp::MtpChunkNumericSnapshot {
        self.draft.test_chunk_snapshot()
    }
    pub(in crate::qwen_forward) fn test_chunk_eq(&self, expected: &mtp::MtpChunkNumericSnapshot) -> bool {
        self.draft.test_chunk_eq(expected)
    }
}
