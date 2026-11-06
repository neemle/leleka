//! Moved out of the parent module by STRA-338: fn put, impl OriginalMtpFullForward, fn overlap, impl OriginalMtpFullForward, impl OriginalMtpDraftProgram, impl OriginalMtpFullForward ....

#[allow(unused_imports)]
use super::*;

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
        window.validate_context(self.inner.context)?;
        window.validate_mtp_geometry()?;
        window.validate_selection(&selection)?;
        if window.rows() != 1
            || rows == 0
            || rows > self.inner.max_t
            || window.first_position().checked_add(rows.max(1)).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || selection.vocabulary() != self.inner.weights.id_vocab
        {
            return Err(Error::InvalidQwenShape);
        }
        let source = window.residuals()?;
        let o = &self.inner;
        if source.qwen_address() % 16 != 0 {
            return Err(Error::InvalidSize);
        }
        let dest = o.mapped_address(o.mapped_window_offset(), rows * 40960)?;
        if overlap(source.qwen_address(), 40960, dest, rows * 40960)? {
            return Err(Error::OutputAliasesInput);
        }
        let staged =
            StagedSource { window, selection, accepted_row: 0, next_j: 0, ready: false, rows, first_repeat: true };
        staged.validate(o.context)?;
        *o.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)? = Some(staged);
        let g = o.context.enter().inspect_err(|_| {
            o.failed.set(true);
            o.context.poison();
            o.context.retain_driver();
        })?;
        let copies = (|| {
            for t in 0..rows {
                o.modules[13].copy_sync(dest + (t * 40960) as u64, source.qwen_address(), 40960)?;
            }
            Ok(())
        })();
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
        self.prepare_round_from_verifier_rows(scalar, ring, window.clone(), window.rows(), false, policy)
    }
    pub(in super::super) fn prepare_round_from_verifier_rows(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        rows: usize,
        first_repeat: bool,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        window.validate_context(self.inner.context)?;
        window.validate_mtp_geometry()?;
        if rows == 0 || rows > self.inner.max_t || if first_repeat { window.rows() != 1 } else { rows != window.rows() }
        {
            return Err(Error::InvalidQwenShape);
        }
        if first_repeat {
            let source = self.inner.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            let source = source.as_ref().ok_or(Error::InvalidQwenShape)?;
            source.validate(self.inner.context)?;
            if !source.ready || !source.first_repeat || source.rows != rows || !Rc::ptr_eq(&source.window, &window) {
                return Err(Error::InvalidQwenShape);
            }
        }
        let source = window.actual_mtp_residual_bank(rows)?;
        let dest = scalar.address(0, rows * 40960)?;
        if source.qwen_address() % 16 != 0
            || dest % 16 != 0
            || overlap(source.qwen_address(), rows * 40960, dest, rows * 40960)?
        {
            return Err(Error::OutputAliasesInput);
        }
        let mut result = self.prepare_round(scalar, ring, rows, policy)?;
        if result.before.len() != 5 || result.before[4].asset != 10 || result.before[4].index != 1 {
            return Err(Error::InvalidQwenShape);
        }
        let n4 = rows * 10240 / 4;
        let mut replacement = Vec::new();
        push(
            &mut replacement,
            10,
            1,
            [n4.div_ceil(256).min(64) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(dest), F::U64(source.qwen_address()), F::I64(n4 as i64)],
        )?;
        result.before[4] = replacement.pop().ok_or(Error::InvalidQwenShape)?;
        result.direct_window = Some(window);
        Ok(result)
    }
}
impl OriginalMtpDraftProgram<'_> {
    pub(crate) fn uses_direct_verifier_window(&self) -> bool {
        self.direct_window.is_some()
    }
}
impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Drop the verifier window the last round staged (the tail owner keeps it until the next stage). The caller drained the stream.
    pub(crate) fn release_staged_source(&self) -> Result<()> {
        self.inner.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.take();
        Ok(())
    }
}

/// The copies of `stage_first_residual_direct`, then the fence. `cuMemcpy` between device addresses is ordered only on the legacy default
/// stream and does not block the host; the draft graph that reads the rows runs on a NON-blocking stream, which the legacy stream does not
/// order against, so without the fence the graph could read a row before its copy finished (cross-stream race, docs/memory-safety-unsafe.md
/// section 6.2). The fence is `cuStreamSynchronize(0)`: it waits for these copies only, not for a verifier commit queued on another stream.
/// A failed copy skips the fence (the caller poisons the context); a failed fence is an error.
pub(super) fn copy_rows_then_fence(
    rows: usize,
    dst: u64,
    src: u64,
    copy: &mut dyn FnMut(u64, u64, usize) -> Result<()>,
    fence: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for row in 0..rows {
        copy(dst + (row * RESIDUAL_ROW_BYTES) as u64, src, RESIDUAL_ROW_BYTES)?;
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
        window.validate_context(o.context)?;
        window.validate_mtp_geometry()?;
        window.validate_selection(&selection)?;
        if window.rows() != 1
            || rows == 0
            || rows > o.max_t
            || window.first_position().checked_add(rows.max(1)).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || selection.vocabulary() != o.weights.id_vocab
        {
            return Err(Error::InvalidQwenShape);
        }
        let src = window.residuals()?.qwen_address();
        let dst = window.actual_mtp_residual_bank(rows)?.qwen_address();
        // Exact row0 self-copy is Original; all later rows are disjoint, whole-owned.
        if src != dst || src % 16 != 0 {
            return Err(Error::InvalidProjectionShape);
        }
        let staged =
            StagedSource { window, selection, accepted_row: 0, next_j: 0, ready: false, rows, first_repeat: true };
        staged.validate(o.context)?;
        *o.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)? = Some(staged);
        let g = o.context.enter().inspect_err(|_| {
            o.failed.set(true);
            o.context.poison();
            o.context.retain_driver();
        })?;
        let copies = copy_rows_then_fence(rows, dst, src, &mut |d, s, n| o.modules[13].copy_sync(d, s, n), &mut || {
            o.modules[13].fence_legacy_stream()
        });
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
