//! Chronological row scan that stages one warming chunk of a `MtpKvPrefill` into a `ReadyMtpKvPrefill`.
use super::*;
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
/// A validated row of the scan: its global index and what the target step produced for it.
struct ScanRow {
    global: usize,
    position: crate::qwen_forward::contract::Position,
    next: TokenId,
}

impl MtpKvPrefill {
    pub(in crate::qwen_forward) fn stage_chunk<'owner, 'binding>(
        &'owner mut self,
        binding: &'binding ModelBinding,
        original: &'owner mut MtpSession,
        txn: &mut QwenChunkTxn<'_, '_>,
        cache: &MoeWeightCache<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<ReadyMtpKvPrefill<'owner, 'binding>> {
        self.validate_original(binding, original, txn.original_session()?)?;
        let (start, end) = self.admit_chunk_range(txn)?;
        let (mut scan, rows) = self.begin_scan(txn)?;
        let env = StageEnv { binding, original, cache };
        for (index, row) in rows.iter().enumerate() {
            self.scan_row(&env, txn, &mut scan, (start, index), (row, &mut cancelled))?;
        }
        let Scan { cells, last, full } = scan;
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
        env: &StageEnv<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        scan: &mut Scan,
        (start, index): (usize, usize),
        (row, cancelled): (&ChunkRowResidual, &mut impl FnMut() -> bool),
    ) -> Result<()> {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let global = start.checked_add(index).ok_or(Error::Overflow)?;
        let (token, position, next, _) = txn.validate_row(row)?;
        self.admit_scanned_row(global, (token, position.get()), next)?;
        if let Some(next) = next {
            self.scan_next(env, txn, scan, row, ScanRow { global, position, next })?;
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
        env: &StageEnv<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        scan: &mut Scan,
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
        frame.validate(env.binding, txn.original_session()?)?;
        if at.global + 2 == self.tokens.len() {
            scan.full = Some(self.hydrate(env, txn, scan, row, (&frame, at.global))?);
        } else if at.global >= self.first_needed {
            self.push_cell(env, txn, scan, row, &frame)?;
        }
        Ok(())
    }
    /// Hydrate only after actual chronological canonical coverage reaches every
    /// cell required by the ordinary prior window.
    fn hydrate(
        &self,
        env: &StageEnv<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        scan: &Scan,
        row: &ChunkRowResidual,
        (frame, global): (&MtpFrame, usize),
    ) -> Result<MtpSession> {
        let mut candidate = self.seed_candidate(env.original, scan, global)?;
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
        env: &StageEnv<'_, '_>,
        txn: &mut QwenChunkTxn<'_, '_>,
        scan: &mut Scan,
        row: &ChunkRowResidual,
        frame: &MtpFrame,
    ) -> Result<()> {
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
