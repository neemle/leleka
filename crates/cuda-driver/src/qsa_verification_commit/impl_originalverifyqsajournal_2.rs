//! Moved out of the parent module by STRA-338: impl OriginalVerifyQsaJournal (2).

#[allow(unused_imports)]
use super::*;

impl<'a, 'ctx> OriginalVerifyQsaJournal<'a, 'ctx> {
    /// EXACT Original commit: restore prewindow tail, append all maxT raw rows
    /// using accepted positions or -1. No batched-prompt rounding substitution.
    pub fn capture_commit_layer(
        &self,
        journal: &OriginalVerifyGdnJournal<'_, 'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
    ) -> Result<()> {
        self.validate_context(journal.context())?;
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let t = journal.geometry().max_t;
        journal.submit(
            capture,
            vec![Command::new(
                "verify_copy_from_mapped_kernel",
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    Arg::Address(i.h(1, 0, 1536)?.qwen_address()),
                    Arg::Address(journal.address("tail_snap", layer * 1536, 1536)?),
                    Arg::I64(96),
                ],
            )?],
        )?;
        drop(i);
        self.capture_append(journal, capture, layer, 0, t, true)
    }
    /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the twelve layers' `capture_commit_layer` (tail restore + all `max_t` row appends) in ONE launch (`draft_commit_qsa_layers`,
    /// one block per layer, rows in order). Only the analytic RoPE variant (`verify_qsa_append_analytic`) is fused: with retained angle tables it returns `Ok(false)` and records nothing.
    pub(crate) fn capture_commit_fused(
        &self,
        journal: &OriginalVerifyGdnJournal<'_, 'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
    ) -> Result<bool> {
        self.validate_context(journal.context())?;
        let r = self.rope;
        if r.angles.is_some() {
            return Ok(false);
        }
        let t = journal.geometry().max_t;
        if t == 0 || t > 8 {
            return Err(Error::InvalidQwenShape);
        }
        let mut tail = [0u64; 12];
        let mut dead = [0u64; 12];
        let mut pooled = [0u64; 12];
        let mut block_pos = [0u64; 12];
        let mut gamma = [0u64; 12];
        for layer in 0..12 {
            let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            tail[layer] = i.h(1, 0, 1536)?.qwen_address();
            dead[layer] = i.h(2, 0, 512)?.qwen_address();
            pooled[layer] = i.h(0, 0, i.image[0].as_ref().ok_or(Error::ContextPoisoned)?.len())?.qwen_address();
            block_pos[layer] = i.h(3, 0, 4)?.qwen_address();
            gamma[layer] = whole(self.context, self.gamma[layer], 512)?;
        }
        let raw = journal.address("idx_raw_L", 0, 512)?;
        let snap = journal.address("tail_snap", 0, 1536)?;
        let commit = journal.address("commit", 0, (t + 2) * 4)?;
        // affine layout: the row append of (layer, row) binds idx_raw_L + (layer * t + row) * 512 and the tail snapshot of a layer is at + layer * 1536 (checked at the far end)
        if journal.address("idx_raw_L", (11 * t + t - 1) * 512, 512)? != raw + ((11 * t + t - 1) * 512) as u64
            || journal.address("tail_snap", 11 * 1536, 1536)? != snap + (11 * 1536) as u64
            || journal.address("commit", (2 + t - 1) * 4, 4)? != commit + ((2 + t - 1) * 4) as u64
        {
            return Err(Error::InvalidQwenShape);
        }
        let positions = r
            .positions
            .map(|b| whole(self.context, b, crate::serving_context::geometry().cells() * 12))
            .transpose()?
            .unwrap_or(0);
        let pack = |a: f32, b: f32| (a.to_bits() as u64) | ((b.to_bits() as u64) << 32);
        let mut words: Vec<u64> = Vec::with_capacity(5 * 12 + 7 + 4);
        for v in [&tail, &dead, &pooled, &block_pos, &gamma] {
            words.extend_from_slice(v)
        }
        words.extend_from_slice(&[raw, snap, commit, positions, t as u64, journal.geometry().max_cells as u64, 0]);
        words.extend_from_slice(&[
            pack(1e-6, r.theta_scale),
            pack(r.freq_scale, r.corr_low),
            pack(r.corr_high, r.ext_factor),
            pack(r.magnitude, 0.0),
        ]);
        journal.submit_launches(
            capture,
            vec![crate::original_verify::kernels::Launch::new(
                &crate::original_verify::draft::DRAFT_COMMIT_QSA,
                crate::original_verify::draft::E_QSA,
                [12, 1, 1],
                [128, 4, 1],
                0,
                vec![crate::original_verify::kernels::A::Words(words)],
            )?],
        )?;
        Ok(true)
    }
    /// Original provisional index append, row by row on the SAME captured stream.
    /// Caller records the tail snapshot before the first group's append.
    pub fn capture_append_rows(
        &self,
        journal: &OriginalVerifyGdnJournal<'_, 'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        begin: usize,
        end: usize,
    ) -> Result<()> {
        self.capture_append(journal, capture, layer, begin, end, false)
    }
    pub(super) fn capture_append(
        &self,
        journal: &OriginalVerifyGdnJournal<'_, 'ctx>,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        begin: usize,
        end: usize,
        commit: bool,
    ) -> Result<()> {
        self.validate_context(journal.context())?;
        let t = journal.geometry().max_t;
        if layer >= 12 || begin >= end || end > t {
            return Err(Error::InvalidQwenShape);
        }
        let i = self.indices[layer].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let gamma = whole(self.context, self.gamma[layer], 512)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(end - begin).map_err(|_| Error::HostAllocation)?;
        let r = self.rope;
        let (name, cos, sin, max_pos) = match r.angles {
            Some((c, s, n)) => (
                "verify_qsa_append_table",
                whole(self.context, c, n * 128)?,
                whole(self.context, s, n * 128)?,
                n as i32,
            ),
            None => ("verify_qsa_append_analytic", 0, 0, 0),
        };
        let positions = r
            .positions
            .map(|b| whole(self.context, b, crate::serving_context::geometry().cells() * 12))
            .transpose()?
            .unwrap_or(0);
        for row in begin..end {
            commands.push(Command::new(
                name,
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    Arg::Address(journal.address("idx_raw_L", (layer * t + row) * 512, 512)?),
                    Arg::Address(if commit {
                        journal.address("commit", (2 + row) * 4, 4)?
                    } else {
                        journal.address("step", row * 16, 4)?
                    }),
                    Arg::I32(0),
                    Arg::Address(gamma),
                    Arg::F32(1e-6),
                    Arg::Address(i.h(1, 0, 1536)?.qwen_address()),
                    Arg::Address(i.h(2, 0, 512)?.qwen_address()),
                    Arg::Address(i.h(0, 0, i.image[0].as_ref().ok_or(Error::ContextPoisoned)?.len())?.qwen_address()),
                    Arg::Address(i.h(3, 0, 4)?.qwen_address()),
                    Arg::I32(journal.geometry().max_cells as i32),
                    Arg::F32(r.theta_scale),
                    Arg::F32(r.freq_scale),
                    Arg::F32(r.corr_low),
                    Arg::F32(r.corr_high),
                    Arg::F32(r.ext_factor),
                    Arg::F32(r.magnitude),
                    Arg::Address(positions),
                    Arg::Address(cos),
                    Arg::Address(sin),
                    Arg::I32(max_pos),
                ],
            )?);
        }
        journal.submit_qsa(capture, commands)
    }
    /// Publish the K/V half of a verifier window only from the append receipts
    /// produced by the full resident QSA sequence.  This is deliberately a
    /// separate, consuming phase: an indexer graph cannot advance K/V coverage.
    pub(crate) fn commit_mapped_prefixes(
        &self,
        bank: &OriginalVerifyBank<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        appended: [OriginalQsaMappedAppend; 12],
    ) -> Result<()> {
        self.validate_context(self.context)?;
        workspace.validate_context(self.context)?;
        let live = self.live.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let (generation, position, rows) = bank.staged_window()?;
        let keep = bank.staged_keep()?;
        if !live.armed
            || live.generation != generation
            || live.position != position
            || live.rows != rows
            || keep == 0
            || keep > rows
        {
            return Err(Error::InvalidQwenShape);
        }
        for (m, a) in self.mapped.iter().zip(appended.iter()) {
            let m = m.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
            if a.first_position() != position
                || a.rows() != rows
                || a.final_prefix().next_position() != position.checked_add(rows).ok_or(Error::InvalidSize)?
            {
                return Err(Error::InvalidQwenShape);
            }
            m.validate_prefix(a.final_prefix())?;
        }
        drop(live);
        for (m, a) in self.mapped.iter().zip(appended) {
            let result = m.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.accept_prefix(workspace, &a, keep);
            if let Err(e) = result {
                self.failed.set(true);
                return Err(e);
            }
        }
        Ok(())
    }
}
