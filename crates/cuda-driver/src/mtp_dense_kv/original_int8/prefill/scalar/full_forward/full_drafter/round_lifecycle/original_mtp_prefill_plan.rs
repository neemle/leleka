//! The public prefill plan of the MTP drafter: read access to its residual, tokens and bulk records, the per-row
//! step words, and OriginalMtpPrefillActions, the iterator that yields the device actions in order.

use super::{
    Error, MTP_ORIGINAL_MAX_CELLS, MtpOriginalInt8, OriginalDeviceResidual, OriginalMtpPrefillAction,
    OriginalMtpPrefillActions, OriginalMtpPrefillPlan, OriginalMtpPrefillSync, OriginalMtpResumePlan, PUBLIC_HEADS,
    PUBLIC_RECORD_WORDS, Result,
};

impl<'source, 'arena, 'loan, 'ctx> OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx> {
    pub(crate) fn residual(&self) -> Option<&OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.residual
    }
    pub(crate) fn tokens(&self) -> &[i32] {
        self.tokens
    }
    /// Bulk path uploads every row, including rows in skipped groups. Mapped
    /// path has no whole-prompt records allocation, matching the Original branch.
    pub(crate) fn bulk_records(&self) -> &[u8] {
        &self.records
    }
    pub(crate) fn metadata_bytes(&self) -> Result<usize> {
        std::mem::size_of::<Self>().checked_add(self.records.capacity()).ok_or(Error::BudgetExceeded)
    }
    pub(crate) fn first_needed(&self) -> i64 {
        self.first_needed
    }
    pub(crate) fn actions(&self) -> OriginalMtpPrefillActions<'_, 'source, 'arena, 'loan, 'ctx> {
        OriginalMtpPrefillActions { plan: self, row: 0, stage: 0, initial: 0, final_sync: false }
    }
    /// Exactly the four step words and all per-head positions for an actual row.
    /// The mapped writer uses this only AFTER that group's capture succeeds.
    pub(crate) fn mapped_row(&self, row: usize) -> Result<(i32, [i32; 4], [i32; PUBLIC_HEADS])> {
        let token = *self.tokens.get(row).ok_or(Error::InvalidSize)?;
        let cell = self.cell0.checked_add(row).ok_or(Error::InvalidSize)?;
        let step = public_step(cell)?;
        Ok((token, step, [step[0]; PUBLIC_HEADS]))
    }
}

pub(super) fn public_step(cell: usize) -> Result<[i32; 4]> {
    let end = cell.checked_add(1).ok_or(Error::InvalidSize)?;
    if end > MTP_ORIGINAL_MAX_CELLS {
        return Err(Error::InvalidQwenShape);
    }
    Ok([cell as i32, end as i32, (end / 4) as i32, end as i32])
}
impl Iterator for OriginalMtpPrefillActions<'_, '_, '_, '_, '_> {
    type Item = OriginalMtpPrefillAction;
    fn next(&mut self) -> Option<Self::Item> {
        use OriginalMtpPrefillAction as A;
        let p = self.plan;
        let n = p.tokens.len();
        let bulk = p.sync == OriginalMtpPrefillSync::Once && n > 0;
        if bulk && self.initial < 2 {
            let action = if self.initial == 0 {
                A::EnsureDeviceRecords { words: n * PUBLIC_RECORD_WORDS }
            } else {
                A::UploadAllRecords
            };
            self.initial += 1;
            return Some(action);
        }
        if self.row < n {
            return Some(self.group_action(n, bulk));
        }
        // Bulk n>0 synchronizes once even when EVERY group was skipped. n==0
        // follows the old mapped branch and performs no synchronization.
        if bulk && !self.final_sync {
            self.final_sync = true;
            return Some(A::Synchronize);
        }
        None
    }
}
impl OriginalMtpPrefillActions<'_, '_, '_, '_, '_> {
    /// The next action of the group that starts at `self.row` (a skipped group, or one stage of a live one).
    fn group_action(&mut self, n: usize, bulk: bool) -> OriginalMtpPrefillAction {
        use OriginalMtpPrefillAction as A;
        let p = self.plan;
        let row = self.row;
        let t = p.max_t.min(n - row);
        if self.stage == 0 && (p.cell0 + row + t) as i64 <= p.first_needed {
            self.row += t;
            return A::SkippedGroup { row, rows: t };
        }
        let action = if bulk { self.bulk_action(n, row, t) } else { self.mapped_action(row, t) };
        self.stage += 1;
        if self.stage == if bulk { 6 } else { 5 } {
            self.stage = 0;
            self.row += t;
        }
        action
    }
    fn bulk_action(&self, n: usize, row: usize, t: usize) -> OriginalMtpPrefillAction {
        use OriginalMtpPrefillAction as A;
        match self.stage {
            0 => A::Capture { rows: t, device_inputs: true },
            1 => A::CopyTokens { source_word: row, words: t },
            2 => A::CopySteps { source_word: n + 4 * row, words: 4 * t },
            3 => A::CopyPositions { source_word: 5 * n + PUBLIC_HEADS * row, words: PUBLIC_HEADS * t },
            4 => self.residual_copy(row, t),
            _ => A::Launch { rows: t, device_inputs: true },
        }
    }
    fn mapped_action(&self, row: usize, t: usize) -> OriginalMtpPrefillAction {
        use OriginalMtpPrefillAction as A;
        match self.stage {
            0 => A::Capture { rows: t, device_inputs: false },
            1 => A::WriteMappedRecords { row, rows: t },
            2 => self.residual_copy(row, t),
            3 => A::Launch { rows: t, device_inputs: false },
            _ => A::Synchronize,
        }
    }
    fn residual_copy(&self, row: usize, t: usize) -> OriginalMtpPrefillAction {
        let row_bytes = self.plan.row_bytes;
        OriginalMtpPrefillAction::CopyResidual { source_byte: row * row_bytes, bytes: t * row_bytes }
    }
}

impl OriginalMtpResumePlan {
    pub(super) fn from_ring(ring: &MtpOriginalInt8<'_>, upto: i64) -> Result<Option<Self>> {
        ring.validate()?;
        // Existing selected owner represents Original mode2 unless its genuine
        // fully-resident fallback succeeded. Optional alternate modes are not
        // accepted by this type and are not guessed from a caller integer.
        if upto <= 0 || ring.fully_resident()? {
            return Ok(None);
        }
        let upto = usize::try_from(upto).map_err(|_| Error::InvalidSize)?;
        if upto > MTP_ORIGINAL_MAX_CELLS || ring.slots == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let end = upto.div_ceil(4);
        Ok(Some(Self { begin: end.saturating_sub(ring.slots), end, slots: ring.slots }))
    }
}
