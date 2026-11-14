//! Chronological row scan that stages one warming chunk of a `MtpKvPrefill` into a `ReadyMtpKvPrefill`.
use super::{
    CellPair, ChunkDraftPublication, DenseKv, Error, ModelBinding, MoeWeightCache, MtpFrame, MtpInput, MtpKvPrefill,
    MtpSession, QwenChunkTxn, Rc, ReadyMtpKvPrefill, Result, Stage, TokenId, VecDeque, WINDOW, Weak, mtp,
};
use crate::qwen_forward::session::chunk::ChunkRowResidual;

/// The mutable coverage a chunk scan accumulates before it is certified.
struct Scan {
    cells: VecDeque<Rc<CellPair>>,
    last: Option<MtpFrame>,
    full: Option<MtpSession>,
}
/// The borrowed model-side handles every row of one chunk is scanned against.
struct StageEnv<'a, 'c> {
    binding: &'a ModelBinding,
    original: &'a MtpSession,
    cache: &'a MoeWeightCache<'c>,
}
/// What a chunk scan reads and accumulates: the borrowed model handles and the coverage collected so far.
struct ChunkScan<'a, 'c> {
    env: StageEnv<'a, 'c>,
    scan: Scan,
}
/// The model binding and the weight cache a warming chunk is staged against.
pub(in crate::qwen_forward) struct ChunkModel<'binding, 'cache, 'ctx> {
    pub(in crate::qwen_forward) binding: &'binding ModelBinding,
    pub(in crate::qwen_forward) cache: &'cache MoeWeightCache<'ctx>,
}
/// One chunk row to scan: the row itself, the chunk's start position and the row's index within the chunk.
struct RowAt<'a> {
    start: usize,
    index: usize,
    row: &'a ChunkRowResidual,
}
/// A scanned row together with the MTP frame minted for it and its global index.
struct FramedRow<'a> {
    row: &'a ChunkRowResidual,
    frame: &'a MtpFrame,
    global: usize,
}
/// A validated row of the scan: its global index and what the target step produced for it.
struct ScanRow {
    global: usize,
    position: crate::qwen_forward::contract::Position,
    next: TokenId,
}

impl MtpKvPrefill {
    pub(in crate::qwen_forward) fn stage_chunk<'owner, 'binding>(
        &'owner mut self,
        model: ChunkModel<'binding, '_, '_>,
        original: &'owner mut MtpSession,
        txn: &mut QwenChunkTxn<'_, '_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ReadyMtpKvPrefill<'owner, 'binding>> {
        let ChunkModel { binding, cache } = model;
        self.validate_original(binding, original, txn.original_session()?)?;
        let (start, end) = self.admit_chunk_range(txn)?;
        let (scan, rows) = self.begin_scan(txn)?;
        let mut state = ChunkScan { env: StageEnv { binding, original, cache }, scan };
        for (index, row) in rows.iter().enumerate() {
            self.scan_row(&mut state, txn, RowAt { start, index, row }, &mut cancelled)?;
        }
        let Scan { cells, last, full } = state.scan;
        let ready = ReadyMtpKvPrefill { owner: self, original, binding, start, end, cells, last, full };
        ready.validate(txn)?;
        Ok(ready)
    }
    fn admit_chunk_range(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<(usize, usize)> {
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
        Ok((start, end))
    }
    fn begin_scan(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<(Scan, Vec<ChunkRowResidual>)> {
        let mut cells = VecDeque::new();
        cells.try_reserve_exact(WINDOW).map_err(|_| Error::InputAllocation)?;
        cells.extend(self.cells.iter().cloned());
        let scan = Scan { cells, last: self.last.clone(), full: None };
        let mut rows = mtp::reserve(txn.rows().len())?;
        rows.extend(txn.rows().iter().cloned());
        Ok((scan, rows))
    }
    fn scan_row(
        &self,
        state: &mut ChunkScan<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        at: RowAt<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let RowAt { start, index, row } = at;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let global = start.checked_add(index).ok_or(Error::Overflow)?;
        let (token, position, next, _) = txn.validate_row(row)?;
        self.admit_scanned_row(global, (token, position.get()), next)?;
        if let Some(next) = next {
            self.scan_next(state, txn, row, ScanRow { global, position, next })?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(())
    }
    fn admit_scanned_row(&self, global: usize, (token, position): (TokenId, u64), next: Option<TokenId>) -> Result<()> {
        if position != global as u64 || token != self.tokens[global] || next != self.tokens.get(global + 1).copied() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn scan_next(
        &self,
        state: &mut ChunkScan<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        row: &ChunkRowResidual,
        at: ScanRow,
    ) -> Result<()> {
        let origin = txn.original_session()?.target_origin()?;
        let frame = MtpFrame {
            binding: self.binding.clone(),
            token: at.next,
            position: at.position,
            origin,
            epoch: Rc::clone(&self.epoch),
            generation: self.generation,
            depth: 0,
        };
        frame.validate(state.env.binding, txn.original_session()?)?;
        let framed = FramedRow { row, frame: &frame, global: at.global };
        if at.global + 2 == self.tokens.len() {
            state.scan.full = Some(self.hydrate(state, txn, framed)?);
        } else if at.global >= self.first_needed {
            self.push_cell(state, txn, framed)?;
        }
        Ok(())
    }
    /// Hydrate only after actual chronological canonical coverage reaches every
    /// cell required by the ordinary prior window.
    fn hydrate(
        &self,
        state: &ChunkScan<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        framed: FramedRow<'_>,
    ) -> Result<MtpSession> {
        let FramedRow { row, frame, global } = framed;
        let env = &state.env;
        let mut candidate = self.seed_candidate(env.original, &state.scan, global)?;
        txn.with_mtp_row(row, |target, actual_position, actual_next, streams, anchor| {
            if actual_position != frame.position || actual_next != frame.token || !anchor.same_prefix(&frame.origin) {
                return Err(Error::IdentityMismatch);
            }
            let input = MtpInput::compute(env.binding, target, frame.clone(), streams, env.cache)?;
            mtp::warm_step(env.binding, target, &mut candidate, input, env.cache)
        })?;
        Ok(candidate)
    }
    fn seed_candidate(&self, original: &MtpSession, scan: &Scan, global: usize) -> Result<MtpSession> {
        let kv = self.seed_kv(scan, global)?;
        Ok(MtpSession {
            binding: original.binding.clone(),
            epoch: Rc::clone(&original.epoch),
            next_position: global as u64,
            kv,
            residual: None,
            target_owner: scan.last.as_ref().map(|f| f.origin.clone()),
            retained: Rc::clone(&original.retained),
        })
    }
    fn seed_kv(&self, scan: &Scan, global: usize) -> Result<DenseKv> {
        let expected = global.min(WINDOW);
        if scan.cells.len() != expected
            || (global > 0 && scan.last.as_ref().is_none_or(|f| f.position.get() + 1 != global as u64))
        {
            return Err(Error::IdentityMismatch);
        }
        let mut retained = mtp::reserve(expected)?;
        retained.extend(scan.cells.iter().cloned());
        Ok(DenseKv {
            binding: self.binding.clone(),
            owner: Rc::clone(&self.epoch),
            next_position: global as u64,
            cells: Rc::new(retained),
            produced: scan.last.clone(),
            parent: Weak::new(),
        })
    }
    fn push_cell(
        &self,
        state: &mut ChunkScan<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        framed: FramedRow<'_>,
    ) -> Result<()> {
        let FramedRow { row, frame, .. } = framed;
        let ChunkScan { env, scan } = state;
        let product = mtp::produce_chunk_kv_only(env.binding, txn, row, frame, env.cache)?;
        let (produced, key, value) = product.consume(env.binding, txn.original_session()?, frame)?;
        super::super::validate_half(&key)?;
        super::super::validate_half(&value)?;
        if scan.cells.len() == WINDOW {
            scan.cells.pop_front();
        }
        scan.cells.push_back(Rc::new(CellPair { key, value }));
        scan.last = Some(produced);
        Ok(())
    }
}
