//! Moved out of the parent module by STRA-338: impl OriginalMtpScalarPrefill (4).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    /// Literal cached device-input or mapped-input per-T graph scheduling.
    /// Unsupported storage/math branches return explicit fallback, never completion.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn record_impl<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &OriginalMtpScalarPolicy,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let kv = &policy.kv;
        if kv.disabled {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Disabled));
        }
        if tokens.is_empty() {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::Empty));
        }
        if kv.mode != 0 || kv.hybrid || kv.rotated || kv.q4 {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedStorage,
            ));
        }
        if kv.alternate_f16 {
            return Ok(DraftKvOutcome::Fallback(DraftKvFallback::AlternateF16));
        }
        if kv.rope_table_enabled || kv.multimodal_positions {
            return Ok(DraftKvOutcome::Fallback(
                DraftKvFallback::UnsupportedRopeTable,
            ));
        }
        if [
            kv.theta_scale,
            kv.freq_scale,
            kv.corr_low,
            kv.corr_high,
            kv.ext_factor,
            kv.mscale,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || kv.theta_scale <= 0.0
            || kv.freq_scale <= 0.0
            || kv.mscale <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        let (weights, embedding) = retained.loans(self.context)?;
        self.validate()?;
        ring.validate_original_main(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        ring.validate_snapshot(prior)?;
        workspace.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if !residual.context_matches(self.context)
            || tokens.len() != residual.rows()
            || tokens.len() > self.prompt_cap
            || cell0
                .checked_add(tokens.len())
                .is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
            || ring.max_t < self.max_t
        {
            return Err(Error::InvalidProjectionShape);
        }
        if tokens
            .iter()
            .any(|t| *t < 0 || *t as usize >= embedding.vocab())
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Original skips WHOLE groups whose end<=first_needed, not individual rows.
        let first_group = (0..tokens.len())
            .step_by(self.max_t)
            .find(|c| cell0 + *c + self.max_t.min(tokens.len() - *c) > first_needed);
        let Some(first_group) = first_group else {
            return Ok(DraftKvOutcome::Skipped);
        };
        let first = cell0 + first_group;
        let end = cell0 + tokens.len();
        let rows = residual.lease_mut();
        let (rh, rbytes) = rows.common_span(OriginalPromptSpan::R)?;
        for own in [&self.scratch, &self.records, &self.status]
            .into_iter()
            .flatten()
        {
            if rh.overlaps(rbytes, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for own in [&self.scratch, &self.records, &self.status]
            .into_iter()
            .flatten()
        {
            ring.reject_state_alias(own)?;
            let h = own.handle.ok_or(Error::ContextPoisoned)?;
            workspace.reject_alias(h, own.bytes)?;
            for other in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    own.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let wr = [
            weights.input.embedding_norm,
            weights.input.embedding_fc,
            weights.input.hidden_norm,
            weights.input.hidden_fc,
            weights.input.gr_norm,
            weights.input.gr_down,
            weights.input.gr_up,
            weights.input.key,
            weights.input.value,
            weights.input.key_norm,
            weights.gr_inject,
        ];
        let extents = [
            10240,
            2560 * 80 * 34,
            40960,
            2560 * 80 * 34,
            40960,
            320 * 10240 * 2,
            10240 * 320 * 2,
            512 * 80 * 34,
            512 * 80 * 34,
            1024,
            4 * 10240 * 2,
        ];
        let mut wh = [rh; 11];
        for i in 0..11 {
            wh[i] = self.external(rows, workspace, ring, wr[i], extents[i])?;
        }
        let eh = self.external(
            rows,
            workspace,
            ring,
            embedding.table,
            embedding.table.bytes,
        )?;
        for i in 0..wr.len() {
            for j in 0..i {
                if wh[i].overlaps(extents[i], wh[j], extents[j])
                    && !(wh[i].qwen_address() == wh[j].qwen_address() && extents[i] == extents[j])
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let key = [
            policy.gr as u32,
            policy.per_group_sync as u32,
            kv.theta_scale.to_bits(),
            kv.freq_scale.to_bits(),
            kv.corr_low.to_bits(),
            kv.corr_high.to_bits(),
            kv.ext_factor.to_bits(),
            kv.mscale.to_bits(),
            0,
        ];
        if self
            .retained
            .as_ref()
            .is_some_and(|old| !Rc::ptr_eq(old, &retained))
            || self
                .ring_id
                .as_ref()
                .is_some_and(|id| !id.same_owner(&prior.owner_id()))
            || self.policy_key.is_some_and(|old| old != key)
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.retained = Some(retained.clone());
        self.ring_id = Some(prior.owner_id());
        self.policy_key = Some(key);
        let generation = ring
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let first_page = first / 4;
        let count = end.div_ceil(4);
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|_| Error::HostAllocation)?;
        let mut changed = Vec::new();
        changed
            .try_reserve_exact(count - first_page)
            .map_err(|_| Error::HostAllocation)?;
        for p in 0..count {
            if p < first_page {
                if let Some(old) = prior.0.pages.get(p) {
                    pages.push(old.clone());
                    continue;
                }
            }
            let mut runs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                runs[i] = zero_bytes(n)?;
            }
            if p < first_page {
                pages.push(Rc::new(Page {
                    runs: runs.map(Vec::into_boxed_slice),
                }));
            } else {
                changed.push(runs);
            }
        }
        // Literal prefill records [tokens n][steps4*n][positions24*n], one upload.
        let mut rec = zero_bytes(tokens.len() * 29 * 4)?;
        let n = tokens.len();
        for (i, token) in tokens.iter().enumerate() {
            let cell = cell0 + i;
            rec[i * 4..i * 4 + 4].copy_from_slice(&token.to_le_bytes());
            for (j, v) in [cell, cell + 1, (cell + 1) / 4, cell + 1]
                .into_iter()
                .enumerate()
            {
                let off = (n + i * 4 + j) * 4;
                rec[off..off + 4].copy_from_slice(&(v as i32).to_le_bytes());
            }
            for h in 0..24 {
                let off = (n * 5 + i * 24 + h) * 4;
                rec[off..off + 4].copy_from_slice(&(cell as i32).to_le_bytes());
            }
        }
        let rb = self.records.as_ref().ok_or(Error::ContextPoisoned)?;
        let rec_h =
            rb.handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(rb.bytes, 0, rec.len())?;
        let mut staging = vec![(rec_h, rec)];
        let mut cmds = Vec::new();
        cmds.try_reserve(128).map_err(|_| Error::HostAllocation)?;
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        ring.execute(workspace, Vec::new())?;
        ring.restore(workspace, prior)?;
        ring.current = None;
        if !policy.per_group_sync {
            self.upload_records(&mut staging)?;
        } else {
            self.upload_records(&mut Vec::new())?;
        }
        staging.clear();
        for (group, c) in (0..n).step_by(self.max_t).enumerate() {
            let t = self.max_t.min(n - c);
            if cell0 + c + t <= first_needed {
                continue;
            }
            let rin = self.address(0, t * 40960)?;
            let emb = self.address(2, t * 10240)?;
            let en = self.address(3, t * 10240)?;
            let e2 = self.address(4, t * 10240)?;
            let hn = self.address(5, t * 40960)?;
            let h2 = self.address(6, t * 40960)?;
            let r = self.address(1, t * 40960)?;
            let mixed = self.address(11, t * 10240)?;
            let tok = self.address(12, t * 4)?;
            let step = self.address(13, t * 16)?;
            let pos = self.address(14, t * 96)?;
            let mut copies = [
                (tok, rec_h.qwen_address() + (c * 4) as u64, t * 4),
                (
                    step,
                    rec_h.qwen_address() + ((n + c * 4) * 4) as u64,
                    t * 16,
                ),
                (
                    pos,
                    rec_h.qwen_address() + ((n * 5 + c * 24) * 4) as u64,
                    t * 96,
                ),
                (
                    rin,
                    rh.checked_subspan(rbytes, c * 40960, t * 40960)?
                        .qwen_address(),
                    t * 40960,
                ),
            ]
            .map(|(dst, src, bytes)| ScalarCommand::Copy { dst, src, bytes });
            let needs_capture = self
                .graphs
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .find_mut(OriginalGraphKey::MtpPrefill {
                    rows: t as u8,
                    device_inputs: !policy.per_group_sync,
                })?
                .is_none();
            if needs_capture {
                // Captured per-T forward owns fixed whole scratch/status and stable arguments.
                Self::kernel(
                    &mut cmds,
                    0,
                    11,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![Arg::U64(self.flag(0, 0)?), Arg::I32(64)],
                )?;
                if policy.per_group_sync {
                    let mapped = self
                        .mapped
                        .try_borrow()
                        .map_err(|_| Error::InvalidQwenShape)?;
                    let m = mapped.as_ref().ok_or(Error::ContextPoisoned)?;
                    for (dst, offset, count) in [
                        (tok, 0, t),
                        (step, self.max_t * 4, t * 4),
                        (pos, self.max_t * 20, t * 24),
                    ] {
                        Self::kernel(
                            &mut cmds,
                            3,
                            2,
                            [1, 1, 1],
                            [128, 1, 1],
                            0,
                            vec![
                                Arg::U64(dst),
                                Arg::U64(m.address(offset, count * 4)?),
                                Arg::I32(count as i32),
                            ],
                        )?;
                    }
                }
                match embedding.kind {
                    EmbeddingKind::Native {
                        kind, row_bytes, ..
                    } => Self::kernel(
                        &mut cmds,
                        1,
                        0,
                        [10, t as u32, 1],
                        [32, 1, 1],
                        0,
                        vec![
                            Arg::I32(kind),
                            Arg::U64(eh.qwen_address()),
                            Arg::U64(row_bytes as u64),
                            Arg::U64(tok),
                            Arg::I64(2560),
                            Arg::U64(emb),
                        ],
                    )?,
                    EmbeddingKind::Compressed {
                        bits,
                        bias,
                        group,
                        codes,
                        scales,
                        offsets,
                        ..
                    } => Self::kernel(
                        &mut cmds,
                        0,
                        5,
                        [10, t as u32, 1],
                        [256, 1, 1],
                        0,
                        vec![
                            Arg::U64(eh.qwen_address()),
                            Arg::U64(eh.qwen_address() + codes as u64),
                            Arg::U64(if offsets {
                                eh.qwen_address() + (codes + scales) as u64
                            } else {
                                0
                            }),
                            Arg::U64(tok),
                            Arg::I64(2560),
                            Arg::I32(bits),
                            Arg::I32(bias),
                            Arg::I32(group as i32),
                            Arg::U64((2560 / (8 / bits)) as u64),
                            Arg::U64((2560 / group) as u64),
                            Arg::U64(emb),
                        ],
                    )?,
                }
                self.finite(&mut cmds, emb, t * 2560, group, 0)?;
                Self::kernel(
                    &mut cmds,
                    3,
                    0,
                    [t as u32, 1, 1],
                    [1024, 1, 1],
                    0,
                    vec![
                        Arg::U64(emb),
                        Arg::U64(wh[0].qwen_address()),
                        Arg::U64(en),
                        Arg::I32(2560),
                        Arg::F32(1e-6),
                    ],
                )?;
                self.finite(&mut cmds, en, t * 2560, group, 1)?;
                let q = self.address(15, 8 * 80 * 36)?;
                Self::quant(&mut cmds, en, q, t)?;
                self.q8_guard(&mut cmds, q, t, group, 2)?;
                Self::project(&mut cmds, wh[1].qwen_address(), q, e2, t, 2560)?;
                self.finite(&mut cmds, e2, t * 2560, group, 2)?;
                Self::kernel(
                    &mut cmds,
                    3,
                    0,
                    [t as u32, 1, 1],
                    [1024, 1, 1],
                    0,
                    vec![
                        Arg::U64(rin),
                        Arg::U64(wh[2].qwen_address()),
                        Arg::U64(hn),
                        Arg::I32(10240),
                        Arg::F32(1e-6),
                    ],
                )?;
                self.finite(&mut cmds, hn, t * 10240, group, 3)?;
                for hc in (0..t * 4).step_by(8) {
                    let cols = 8.min(t * 4 - hc);
                    Self::quant(&mut cmds, hn + (hc * 10240) as u64, q, cols)?;
                    self.q8_guard(&mut cmds, q, cols, group, 4)?;
                    Self::project(
                        &mut cmds,
                        wh[3].qwen_address(),
                        q,
                        h2 + (hc * 10240) as u64,
                        cols,
                        2560,
                    )?;
                }
                self.finite(&mut cmds, h2, t * 10240, group, 4)?;
                Self::kernel(
                    &mut cmds,
                    0,
                    4,
                    [40, t as u32, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        Arg::U64(h2),
                        Arg::U64(e2),
                        Arg::U64(r),
                        Arg::I64(2560),
                        Arg::I32(4),
                    ],
                )?;
                self.finite(&mut cmds, r, t * 10240, group, 5)?;
                self.gr(&mut cmds, t, &wh, policy)?;
                self.finite(&mut cmds, self.address(9, t * 16)?, t * 4, group, 6)?;
                self.finite(&mut cmds, self.address(7, t * 40960)?, t * 10240, group, 6)?;
                self.finite(&mut cmds, self.address(8, t * 1280)?, t * 320, group, 7)?;
                self.finite(&mut cmds, self.address(10, t * 16)?, t * 4, group, 7)?;
                self.finite(&mut cmds, mixed, t * 2560, group, 8)?;
                Self::quant(&mut cmds, mixed, q, t)?;
                self.q8_guard(&mut cmds, q, t, group, 9)?;
                let (kc, vc) = self.current_kv(ring)?;
                Self::project(&mut cmds, wh[7].qwen_address(), q, kc, t, 512)?;
                self.finite(&mut cmds, kc, t * 512, group, 10)?;
                Self::project(&mut cmds, wh[8].qwen_address(), q, vc, t, 512)?;
                self.finite(&mut cmds, vc, t * 512, group, 11)?;
                for row in 0..t {
                    let k = kc + (row * 2048) as u64;
                    Self::kernel(
                        &mut cmds,
                        2,
                        9,
                        [2, 1, 1],
                        [256, 1, 1],
                        0,
                        vec![
                            Arg::U64(k),
                            Arg::U64(wh[9].qwen_address()),
                            Arg::U64(k),
                            Arg::I32(256),
                            Arg::F32(1e-6),
                        ],
                    )?;
                    self.finite(&mut cmds, k, 512, group, 12)?;
                    Self::kernel(
                        &mut cmds,
                        3,
                        1,
                        [4, 2, 1],
                        [32, 1, 1],
                        0,
                        vec![
                            Arg::U64(k),
                            Arg::U64(k),
                            Arg::I32(2),
                            Arg::I32(256),
                            Arg::I32(64),
                            Arg::F32(kv.theta_scale),
                            Arg::F32(kv.freq_scale),
                            Arg::F32(kv.corr_low),
                            Arg::F32(kv.corr_high),
                            Arg::F32(kv.ext_factor),
                            Arg::F32(kv.mscale),
                            Arg::U64(pos + (row * 96) as u64),
                            Arg::U64(0),
                            Arg::Words3([0; 3]),
                        ],
                    )?;
                    self.finite(&mut cmds, k, 512, group, 13)?;
                    let mut host = [0u64; 8];
                    host[2..6].copy_from_slice(&ring.host_addresses()?);
                    // Literal step append kernel and actual private step record, not batched prompt arithmetic.
                    Self::kernel(
                        &mut cmds,
                        5,
                        0,
                        [2, 4, 2],
                        [64, 1, 1],
                        0,
                        vec![
                            Arg::U64(ring.address(0)?),
                            Arg::U64(ring.address(1)?),
                            Arg::U64(ring.address(2)?),
                            Arg::U64(ring.address(3)?),
                            Arg::U64(ring.address(4)?),
                            Arg::U64(step + (row * 16) as u64),
                            Arg::U64(k),
                            Arg::U64(vc + (row * 2048) as u64),
                            Arg::I32(2),
                            Arg::I32(256),
                            Arg::I32(4),
                            Arg::U64(host[2]),
                            Arg::U64(host[3]),
                            Arg::U64(host[4]),
                            Arg::U64(host[5]),
                        ],
                    )?;
                }
                Self::kernel(
                    &mut cmds,
                    3,
                    3,
                    [64, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        Arg::U64(ring.address(2)?),
                        Arg::U64(ring.address(3)?),
                        Arg::U64(ring.address(4)?),
                        Arg::U64(step),
                        Arg::I32(t as i32),
                        Arg::U64(self.flag(0, 14)?),
                    ],
                )?;
            }
            if cancelled() {
                self.drain_graphs(rows, workspace)?;
                return Ok(DraftKvOutcome::Cancelled);
            }
            if let Err(primary) = self.enqueue_group(
                t,
                group,
                policy.per_group_sync,
                &retained,
                ring,
                &mut cmds,
                if policy.per_group_sync {
                    &mut copies[3..]
                } else {
                    &mut copies[..]
                },
                &tokens[c..c + t],
                cell0 + c,
            ) {
                let drained = self.drain_graphs(rows, workspace);
                return combine(Err(primary), drained);
            }
            cmds.clear();
            if policy.per_group_sync {
                self.drain_graphs(rows, workspace)?;
            }
        }
        if !policy.per_group_sync {
            self.drain_graphs(rows, workspace)?;
        }
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            ring.read_encoded_page(first_page + p, runs)?;
        }
        for runs in changed {
            pages.push(Rc::new(Page {
                runs: runs.map(Vec::into_boxed_slice),
            }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: ring.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        ring.current = Some(snapshot.clone());
        ring.generation = generation;
        Ok(DraftKvOutcome::Completed(CompletedDraftKv {
            snapshot,
            first_materialized: first,
            end,
            generation,
        }))
    }
}
