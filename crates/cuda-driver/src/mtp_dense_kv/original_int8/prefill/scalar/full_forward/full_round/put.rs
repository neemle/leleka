//! Staging of the first-round residual and verifier window for the MTP draft program: writes the mapped cell records,
//! repeats or direct-copies the completed residual rows (cross-stream fence) and rebinds a round to the verifier bank.

use super::{
    DirectVerifierRows, Error, F, LaunchShape, MTP_ORIGINAL_MAX_CELLS, MtpOriginalInt8, NativeHeadSelection,
    OriginalMtpDraftProgram, OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpScalarPrefill,
    OriginalVerifyWindow, Rc, Result, StagedSource, combine, full_mapped, push,
};

pub(super) fn put(m: &mut full_mapped::MappedOwner, max_t: usize, row: usize, cell: usize) -> Result<()> {
    if row >= 2 * max_t || cell >= 262144 {
        return Err(Error::InvalidQwenShape);
    }
    for (j, n) in [cell, cell + 1, (cell + 1) / 4, cell + 1].into_iter().enumerate() {
        m.write(max_t * 4 + 64 + row * 16 + j * 4, &(n as i32).to_le_bytes())?;
    }
    for h in 0..24 {
        m.write(max_t * 36 + 128 + row * 96 + h * 4, &(cell as i32).to_le_bytes())?;
    }
    Ok(())
}

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Literal draft_first: repeat the ONE genuine completed target residual/token
    /// with synchronous device copies BEFORE the first round's capture. No fake
    /// verifier window of repeated rows is constructed.
    pub(crate) fn stage_first_residual(
        &self,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        selection: NativeHeadSelection,
        rows: usize,
    ) -> Result<()> {
        self.validate_context(self.inner.context)?;
        self.check_first_repeat(&window, &selection, rows)?;
        let source = window.residuals()?.qwen_address();
        let dest = self.check_staging_window(source, rows)?;
        self.install_staged(window, selection, rows)?;
        let row_bytes = self.residual_row_bytes();
        self.run_staging(|| {
            for t in 0..rows {
                self.inner.modules[13].copy_sync(dest + (t * row_bytes) as u64, source, row_bytes)?;
            }
            Ok(())
        })
    }
    /// Bytes of one verifier residual row: the hyper-connection streams in f32.
    pub(super) fn residual_row_bytes(&self) -> usize {
        self.shape().hc_width() * 4
    }
    /// The mapped window address the `rows` repeated residual rows are copied to; it must not overlap the source row.
    fn check_staging_window(&self, source: u64, rows: usize) -> Result<u64> {
        let o = &self.inner;
        if !source.is_multiple_of(16) {
            return Err(Error::InvalidSize);
        }
        let row_bytes = self.residual_row_bytes();
        let dest = o.mapped_address(o.mapped_window_offset(), rows * row_bytes)?;
        if overlap(source, row_bytes, dest, rows * row_bytes)? {
            return Err(Error::OutputAliasesInput);
        }
        Ok(dest)
    }
    /// One genuine completed row repeated `rows` times: the window is a single real row inside the cell range.
    fn check_first_repeat(
        &self,
        window: &OriginalVerifyWindow<'ctx>,
        selection: &NativeHeadSelection,
        rows: usize,
    ) -> Result<()> {
        window.validate_context(self.inner.context)?;
        window.validate_mtp_geometry()?;
        window.validate_selection(selection)?;
        if window.rows() != 1
            || rows == 0
            || rows > self.inner.max_t
            || window.first_position().checked_add(rows.max(1)).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || selection.vocabulary() != self.inner.weights.id_vocab
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Retain the window as the not yet ready first-repeat staged source.
    fn install_staged(
        &self,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        selection: NativeHeadSelection,
        rows: usize,
    ) -> Result<()> {
        let o = &self.inner;
        let staged =
            StagedSource { window, selection, accepted_row: 0, next_j: 0, ready: false, rows, first_repeat: true };
        staged.validate(o.context)?;
        *o.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)? = Some(staged);
        Ok(())
    }
    /// Run the staging copies inside the context; a failed copy or pop fails and poisons the owner. The staged
    /// source becomes ready only after a clean completion.
    fn run_staging(&self, copies: impl FnOnce() -> Result<()>) -> Result<()> {
        let o = &self.inner;
        let g = o.context.enter().inspect_err(|_| {
            o.failed.set(true);
            o.context.poison();
            o.context.retain_driver();
        })?;
        let copies = copies();
        let pop = g.finish();
        if copies.is_err() || pop.is_err() {
            o.failed.set(true);
            o.context.poison();
            o.context.retain_driver();
        }
        combine(copies, pop)?;
        o.source
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_mut()
            .ok_or(Error::InvalidQwenShape)?
            .ready = true;
        Ok(())
    }
}

pub(super) fn overlap(a: u64, an: usize, b: u64, bn: usize) -> Result<bool> {
    let ae = a.checked_add(an as u64).ok_or(Error::InvalidSize)?;
    let be = b.checked_add(bn as u64).ok_or(Error::InvalidSize)?;
    Ok(a < be && b < ae)
}

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Literal Original bind/capture coupling. The completed verifier allocation
    /// is retained BEFORE capture and its actual DEVICE R is the kernel source.
    /// The copy_from_mapped kernel name does not imply the argument is mapped RAM.
    pub fn prepare_round_from_verifier(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        window.validate_context(self.inner.context)?;
        window.validate_mtp_geometry()?;
        let rows = DirectVerifierRows { window: window.clone(), rows: window.rows(), first_repeat: false };
        self.prepare_round_from_verifier_rows(scalar, ring, rows, policy)
    }
    pub(in super::super) fn prepare_round_from_verifier_rows(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        source_rows: DirectVerifierRows<'ctx>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        let DirectVerifierRows { window, rows, first_repeat } = source_rows;
        window.validate_context(self.inner.context)?;
        window.validate_mtp_geometry()?;
        self.check_verifier_rows(&window, rows, first_repeat)?;
        let source = window.actual_mtp_residual_bank(rows)?.qwen_address();
        let row_bytes = self.residual_row_bytes();
        let dest = scalar.address(0, rows * row_bytes)?;
        check_direct_bank(source, dest, (rows, row_bytes))?;
        let mut result = self.prepare_round(scalar, ring, rows, policy)?;
        replace_residual_copy(&mut result, (rows, row_bytes), (dest, source))?;
        result.direct_window = Some(window);
        Ok(result)
    }
    /// The verifier window must hold `rows` rows (a single row for the first repeat, which must be staged).
    fn check_verifier_rows(
        &self,
        window: &Rc<OriginalVerifyWindow<'ctx>>,
        rows: usize,
        first_repeat: bool,
    ) -> Result<()> {
        if rows == 0 || rows > self.inner.max_t || if first_repeat { window.rows() != 1 } else { rows != window.rows() }
        {
            return Err(Error::InvalidQwenShape);
        }
        if first_repeat {
            self.check_staged_repeat(window, rows)?;
        }
        Ok(())
    }
    /// The staged source must be the ready first repeat of exactly this window and row count.
    fn check_staged_repeat(&self, window: &Rc<OriginalVerifyWindow<'ctx>>, rows: usize) -> Result<()> {
        let source = self.inner.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let source = source.as_ref().ok_or(Error::InvalidQwenShape)?;
        source.validate(self.inner.context)?;
        if !source.ready || !source.first_repeat || source.rows != rows || !Rc::ptr_eq(&source.window, window) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
/// Swap the program's fifth `before` command (the residual copy) for a copy from the verifier's own bank.
fn replace_residual_copy(
    result: &mut OriginalMtpDraftProgram<'_>,
    (rows, row_bytes): (usize, usize),
    (dest, src): (u64, u64),
) -> Result<()> {
    if result.before.len() != 5 || result.before[4].asset != 10 || result.before[4].index != 1 {
        return Err(Error::InvalidQwenShape);
    }
    let n4 = rows * row_bytes / 16;
    let mut replacement = Vec::new();
    push(
        &mut replacement,
        10,
        1,
        LaunchShape::new([n4.div_ceil(256).min(64) as u32, 1, 1], [256, 1, 1], 0),
        vec![F::U64(dest), F::U64(src), F::I64(n4 as i64)],
    )?;
    result.before[4] = replacement.pop().ok_or(Error::InvalidQwenShape)?;
    Ok(())
}
impl OriginalMtpDraftProgram<'_> {
    pub(crate) fn uses_direct_verifier_window(&self) -> bool {
        self.direct_window.is_some()
    }
}
impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Drop the verifier window the last round staged (the tail owner keeps it until the next stage). The caller
    /// drained the stream.
    pub(crate) fn release_staged_source(&self) -> Result<()> {
        self.inner.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.take();
        Ok(())
    }
}

/// The copies of `stage_first_residual_direct`, then the fence. `cuMemcpy` between device addresses is ordered only on
/// the legacy default stream and does not block the host; the draft graph that reads the rows runs on a NON-blocking
/// stream, which the legacy stream does not order against, so without the fence the graph could read a row before its
/// copy finished (cross-stream race). The fence is `cuStreamSynchronize(0)`:
/// it waits for these copies only, not for a verifier commit queued on another stream. A failed copy skips the fence
/// (the caller poisons the context); a failed fence is an error.
pub(super) fn copy_rows_then_fence(
    (rows, row_bytes): (usize, usize),
    dst: u64,
    src: u64,
    copy: &mut dyn FnMut(u64, u64, usize) -> Result<()>,
    fence: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for row in 0..rows {
        copy(dst + (row * row_bytes) as u64, src, row_bytes)?;
    }
    fence()
}

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Literal mtp.cpp834: actual synchronous D2D into Verifier's OWN R bank,
    /// before capture. Repeated scratch rows do not become verification results.
    pub(in super::super) fn stage_first_residual_direct(
        &self,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        selection: NativeHeadSelection,
        rows: usize,
    ) -> Result<()> {
        let o = &self.inner;
        o.validate(o.context)?;
        self.check_first_repeat(&window, &selection, rows)?;
        let (src, dst) = row0_self_copy(&window, rows)?;
        self.install_staged(window, selection, rows)?;
        self.run_staging(|| {
            let rows = (rows, self.residual_row_bytes());
            copy_rows_then_fence(rows, dst, src, &mut |d, s, n| o.modules[13].copy_sync(d, s, n), &mut || {
                o.modules[13].fence_legacy_stream()
            })
        })
    }
}
/// The verifier bank's row 0 and the source residual: an exact aligned self-copy.
fn row0_self_copy(window: &OriginalVerifyWindow<'_>, rows: usize) -> Result<(u64, u64)> {
    let src = window.residuals()?.qwen_address();
    let dst = window.actual_mtp_residual_bank(rows)?.qwen_address();
    // Exact row0 self-copy is Original; all later rows are disjoint, whole-owned.
    if src != dst || src % 16 != 0 {
        return Err(Error::InvalidProjectionShape);
    }
    Ok((src, dst))
}
/// The verifier's bank and the scalar destination must be 16-byte aligned and disjoint.
fn check_direct_bank(source: u64, dest: u64, (rows, row_bytes): (usize, usize)) -> Result<()> {
    if !source.is_multiple_of(16)
        || !dest.is_multiple_of(16)
        || overlap(source, rows * row_bytes, dest, rows * row_bytes)?
    {
        return Err(Error::OutputAliasesInput);
    }
    Ok(())
}
