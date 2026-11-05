//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Builds the literal full=true T1 prefix with genuine retained model roles.
    /// The resulting graph resource owns all scratch, records, weights and ring;
    /// this method neither launches nor declares any input/output complete.
    pub(super) fn prefix_commands(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        t: usize,
        step_row: usize,
    ) -> Result<(Vec<ScalarCommand>, Option<OriginalMtpNativeGather<'ctx>>)> {
        self.validate_context(scalar.context)?;
        validate_scalar_prefix(scalar)?;
        ring.validate_context(scalar.context)?;
        policy.validate_selected()?;
        if scalar.has_pending {
            return Err(Error::InvalidQwenShape);
        }
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        let retained = Rc::clone(&self.inner.weights.prefix);
        retained.validate_context(scalar.context)?;
        let weights = &retained.roles;
        let embedding = match &retained.embedding {
            PrefixEmbedding::Device { bank } => Some(bank.loans(scalar.context)?.1),
            PrefixEmbedding::Native(_) => None,
        };
        let wr = weights.each_ref().map(|b| Rc::as_ref(b));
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
        ring.validate_original_main(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        let eh = scalar
            .scratch
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?;
        let mut wh = [eh; 11];
        for i in 0..11 {
            checked(scalar.context, wr[i], extents[i])?;
            wh[i] = wr[i].handle.ok_or(Error::ContextPoisoned)?;
        }
        for b in wr.into_iter().chain(embedding.as_ref().map(|e| e.table)) {
            ring.reject_state_alias(b)?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for output in [&scalar.scratch, &scalar.status, &scalar.records]
                .into_iter()
                .flatten()
            {
                if h.overlaps(
                    b.bytes,
                    output.handle.ok_or(Error::ContextPoisoned)?,
                    output.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for output in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    b.bytes,
                    output.handle.ok_or(Error::ContextPoisoned)?,
                    output.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if t == 0
            || t > self.inner.max_t
            || t > scalar.max_t
            || t > ring.max_t
            // Window ring (mtp.cpp: ring = window + 4 * max_t + 64 cells, 4 per
            // slot) or the Original fully-resident retry (one slot per page).
            || (ring.slots != (MTP_ORIGINAL_WINDOW + 4 * ring.max_t + 64).div_ceil(4)
                && ring.slots != MTP_ORIGINAL_MAX_CELLS / 4)
            || step_row
                .checked_add(t)
                .is_none_or(|n| n > 2 * self.inner.max_t)
        {
            return Err(Error::InvalidQwenShape);
        }
        let kv = &policy.kv;
        let group = 0usize;
        let prefix_policy = OriginalMtpScalarPolicy {
            gr: policy.gr,
            per_group_sync: false,
            kv: DraftKvPolicy {
                disabled: kv.disabled,
                hybrid: kv.hybrid,
                rotated: kv.rotated,
                q4: kv.q4,
                alternate_f16: kv.alternate_f16,
                mode: kv.mode,
                rope_table_enabled: kv.rope_table_enabled,
                multimodal_positions: kv.multimodal_positions,
                theta_scale: kv.theta_scale,
                freq_scale: kv.freq_scale,
                corr_low: kv.corr_low,
                corr_high: kv.corr_high,
                ext_factor: kv.ext_factor,
                mscale: kv.mscale,
            },
        };
        let rin = scalar.address(0, t * 40960)?;
        let emb = scalar.address(2, t * 10240)?;
        let en = scalar.address(3, t * 10240)?;
        let e2 = scalar.address(4, t * 10240)?;
        let hn = scalar.address(5, t * 40960)?;
        let h2 = scalar.address(6, t * 40960)?;
        let r = scalar.address(1, t * 40960)?;
        let mixed = scalar.address(11, t * 10240)?;
        let tok = scalar.address(12, t * 4)?;
        let step = self.inner.address(31)? + (step_row * 16) as u64;
        let pos = self.inner.address(32)? + (step_row * 96) as u64;
        let policy = &prefix_policy;
        let mut cmds = Vec::new();
        cmds.try_reserve_exact(128)
            .map_err(|_| Error::HostAllocation)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            0,
            11,
            [1, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(scalar.flag(0, 0)?), Arg::I32(16)],
        )?;
        let mut native_embedding = None;
        if let PrefixEmbedding::Native(e) = &retained.embedding {
            let scratch = scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            let h = scratch.handle.ok_or(Error::ContextPoisoned)?;
            native_embedding = Some(e.gather_plan(
                scalar.context,
                h.checked_subspan(scratch.bytes, scalar.layout.offsets[12], t * 4)?,
                h.checked_subspan(scratch.bytes, scalar.layout.offsets[2], t * 10240)?,
                t,
            )?);
        }
        if let Some(embedding) = embedding {
            let eh = embedding.table.handle.ok_or(Error::ContextPoisoned)?;
            match embedding.kind {
                EmbeddingKind::Native {
                    kind, row_bytes, ..
                } => OriginalMtpScalarPrefill::kernel(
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
                } => OriginalMtpScalarPrefill::kernel(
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
        }
        scalar.finite(&mut cmds, emb, t * 2560, group, 0)?;
        OriginalMtpScalarPrefill::kernel(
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
        scalar.finite(&mut cmds, en, t * 2560, group, 1)?;
        let q = scalar.address(15, 8 * 80 * 36)?;
        OriginalMtpScalarPrefill::quant(&mut cmds, en, q, t)?;
        scalar.q8_guard(&mut cmds, q, t, group, 2)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[1].qwen_address(), q, e2, t, 2560)?;
        scalar.finite(&mut cmds, e2, t * 2560, group, 2)?;
        OriginalMtpScalarPrefill::kernel(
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
        scalar.finite(&mut cmds, hn, t * 10240, group, 3)?;
        for hc in (0..t * 4).step_by(8) {
            let cols = 8.min(t * 4 - hc);
            OriginalMtpScalarPrefill::quant(&mut cmds, hn + (hc * 10240) as u64, q, cols)?;
            scalar.q8_guard(&mut cmds, q, cols, group, 4)?;
            OriginalMtpScalarPrefill::project(
                &mut cmds,
                wh[3].qwen_address(),
                q,
                h2 + (hc * 10240) as u64,
                cols,
                2560,
            )?;
        }
        scalar.finite(&mut cmds, h2, t * 10240, group, 4)?;
        OriginalMtpScalarPrefill::kernel(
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
        scalar.finite(&mut cmds, r, t * 10240, group, 5)?;
        scalar.gr(&mut cmds, t, &wh, policy)?;
        scalar.finite(&mut cmds, scalar.address(9, t * 16)?, t * 4, group, 6)?;
        scalar.finite(
            &mut cmds,
            scalar.address(7, t * 40960)?,
            t * 10240,
            group,
            6,
        )?;
        scalar.finite(&mut cmds, scalar.address(8, t * 1280)?, t * 320, group, 7)?;
        scalar.finite(&mut cmds, scalar.address(10, t * 16)?, t * 4, group, 7)?;
        scalar.finite(&mut cmds, mixed, t * 2560, group, 8)?;
        OriginalMtpScalarPrefill::quant(&mut cmds, mixed, q, t)?;
        scalar.q8_guard(&mut cmds, q, t, group, 9)?;
        let (kc, vc) = scalar.current_kv(ring)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[7].qwen_address(), q, kc, t, 512)?;
        scalar.finite(&mut cmds, kc, t * 512, group, 10)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[8].qwen_address(), q, vc, t, 512)?;
        scalar.finite(&mut cmds, vc, t * 512, group, 11)?;
        for row in 0..t {
            let k = kc + (row * 2048) as u64;
            OriginalMtpScalarPrefill::kernel(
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
            scalar.finite(&mut cmds, k, 512, group, 12)?;
            OriginalMtpScalarPrefill::kernel(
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
            scalar.finite(&mut cmds, k, 512, group, 13)?;
            let mut host = [0u64; 8];
            host[2..6].copy_from_slice(&ring.host_addresses()?);
            // Literal step append kernel and actual private step record, not batched prompt arithmetic.
            OriginalMtpScalarPrefill::kernel(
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
        OriginalMtpScalarPrefill::kernel(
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
                Arg::U64(scalar.flag(0, 14)?),
            ],
        )?;
        Ok((cmds, native_embedding))
    }

    // Called ONLY at scalar capture preparation, immediately after the genuine
    // prefix plan builder has emitted its real current step append commands.
    pub(in super::super) fn program(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prefix: Vec<ScalarCommand>,
        policy: &OriginalMtpFullPolicy,
        native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
        step_row: usize,
    ) -> Result<OriginalMtpForwardProgram<'ctx>> {
        validate_scalar_prefix(scalar)?;
        ring.validate_context(self.inner.context)?;
        self.validate_context(scalar.context)?;
        let scratch = self.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        ring.reject_state_alias(scratch)?;
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        for b in self
            .inner
            .weights
            .prefix
            .roles
            .iter()
            .chain(self.inner.weights.roles.iter())
            .chain([&self.inner.weights.experts, &self.inner.weights.head])
            .chain([
                scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.status.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.records.as_ref().ok_or(Error::ContextPoisoned)?,
            ])
        {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                let genuine_shared = self.inner.shares_original(scalar)
                    && Rc::ptr_eq(b, scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
                if !genuine_shared {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        for extra in self.inner.extras.iter().flatten() {
            ring.reject_state_alias(extra)?;
            let h = extra.handle.ok_or(Error::ContextPoisoned)?;
            for b in self
                .inner
                .weights
                .prefix
                .roles
                .iter()
                .chain(self.inner.weights.roles.iter())
                .chain([&self.inner.weights.experts, &self.inner.weights.head])
                .chain([
                    scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                    scalar.status.as_ref().ok_or(Error::ContextPoisoned)?,
                    scalar.records.as_ref().ok_or(Error::ContextPoisoned)?,
                ])
            {
                ring.reject_state_alias(b)?;
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for b in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for b in ring.buffers()?.iter().flatten() {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let p = ForwardPrefix {
            scalar,
            ring,
            step: self.inner.address(31)? + (step_row * 16) as u64,
            pos: self.inner.address(32)? + (step_row * 96) as u64,
            q: scalar.address(15, 8 * 80 * 36)?,
            r: scalar.address(1, 40960)?,
            mixed: scalar.address(11, 10240)?,
            inj: scalar.address(10, 16)?,
        };
        let commands = self.plan(&p, policy)?;
        let mut modules = Vec::new();
        modules
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for m in &scalar.modules {
            modules.push(Rc::clone(m.as_ref().ok_or(Error::ContextPoisoned)?));
        }
        let window = abi::Arguments::new(vec![
            abi::Arg::U64(p.step),
            abi::Arg::I32(32768),
            abi::Arg::U64(self.inner.attention(ring)?.3),
            abi::Arg::I64(32768),
        ])?;
        let coupled_stage = if policy.coupled_j == Some(0) {
            let base = self.inner.max_t * 236 + 384;
            Some(FA::new(vec![
                F::U64(self.inner.mapped_address(base, 64)?),
                F::U64(self.inner.mapped_address(base + 64, 4096 * 4)?),
                F::U64(self.inner.address(28)?),
                F::U64(self.inner.address(29)?),
                F::I32(4096),
            ])?)
        } else {
            None
        };
        Ok(OriginalMtpForwardProgram {
            context: scalar.context,
            prefix_modules: modules.try_into().map_err(|_| Error::InvalidSize)?,
            prefix_scratch: Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_status: Rc::clone(scalar.status.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_records: Rc::clone(scalar.records.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_mapped: Rc::clone(&scalar.mapped),
            ring: ring.retain_physical_resources()?,
            tail: Rc::clone(&self.inner),
            prefix,
            tail_commands: commands,
            split: Box::new(full_abi::Copy2D::q_split(
                self.inner.address(0)?,
                self.inner.address(1)?,
            )),
            window,
            tail_reset: Arguments::new(vec![
                Arg::U64(self.inner.address(27)?),
                Arg::I32(TAIL_FLAGS as i32),
            ])?,
            native_embedding,
            coupled_stage,
            residual_offset: scalar.layout.offsets[1],
            input_address: scalar.address(0, 40960)?,
            token_address: scalar.address(12, 4)?,
        })
    }
}
