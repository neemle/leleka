//! Phases of `OriginalMtpFullForward::prefix_commands`, split out by STRA-338 (size). Each helper keeps the
//! original statement order, so the command list and the error precedence are unchanged.

#[allow(unused_imports)]
use super::*;

/// Device addresses of the scratch regions and step records that one prefix build touches.
pub(super) struct PrefixAddrs {
    pub(super) rin: u64,
    pub(super) emb: u64,
    pub(super) en: u64,
    pub(super) e2: u64,
    pub(super) hn: u64,
    pub(super) h2: u64,
    pub(super) r: u64,
    pub(super) mixed: u64,
    pub(super) tok: u64,
    pub(super) step: u64,
    pub(super) pos: u64,
}

const PREFIX_WEIGHT_EXTENTS: [usize; 11] = [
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

impl<'ctx> OriginalMtpFullForward<'ctx> {
    pub(super) fn prefix_preflight(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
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
        Ok(())
    }

    /// Validates the main ring and every prefix weight against its extent; returns the weight handles.
    fn prefix_weight_handles(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        wr: &[&DeviceBuffer<'ctx>; 11],
    ) -> Result<[BufferHandle; 11]> {
        ring.validate_original_main(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        let eh = scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut wh = [eh; 11];
        for i in 0..11 {
            checked(scalar.context, wr[i], PREFIX_WEIGHT_EXTENTS[i])?;
            wh[i] = wr[i].handle.ok_or(Error::ContextPoisoned)?;
        }
        Ok(wh)
    }

    /// No weight (or the embedding table) may overlap a scratch, status, record or ring-state output.
    fn prefix_reject_aliases(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        wr: [&DeviceBuffer<'ctx>; 11],
        embedding: Option<&OriginalMtpEmbedding<'_, 'ctx>>,
    ) -> Result<()> {
        for b in wr.into_iter().chain(embedding.map(|e| e.table)) {
            ring.reject_state_alias(b)?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for output in [&scalar.scratch, &scalar.status, &scalar.records].into_iter().flatten() {
                if h.overlaps(b.bytes, output.handle.ok_or(Error::ContextPoisoned)?, output.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for output in ring.buffers()?.iter().flatten() {
                if h.overlaps(b.bytes, output.handle.ok_or(Error::ContextPoisoned)?, output.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }

    /// Validates the retained prefix roles against the scalar scratch and ring; returns their handles and the
    /// device embedding loan (none for a native mapped embedding).
    pub(super) fn prefix_roles<'a>(
        scalar: &'a OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        retained: &'a OriginalMtpRetainedPrefix<'ctx>,
    ) -> Result<([BufferHandle; 11], Option<OriginalMtpEmbedding<'a, 'ctx>>)> {
        retained.validate_context(scalar.context)?;
        let weights = &retained.roles;
        let embedding = match &retained.embedding {
            PrefixEmbedding::Device { bank } => Some(bank.loans(scalar.context)?.1),
            PrefixEmbedding::Native(_) => None,
        };
        let wr = weights.each_ref().map(|b| Rc::as_ref(b));
        let wh = Self::prefix_weight_handles(scalar, ring, &wr)?;
        Self::prefix_reject_aliases(scalar, ring, wr, embedding.as_ref())?;
        Ok((wh, embedding))
    }

    /// Command list with its reserved capacity and the leading flag-clearing kernel.
    pub(super) fn prefix_start(scalar: &OriginalMtpScalarPrefill<'ctx>) -> Result<Vec<ScalarCommand>> {
        let mut cmds = Vec::new();
        cmds.try_reserve_exact(128).map_err(|_| Error::HostAllocation)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            0,
            11,
            [1, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(scalar.flag(0, 0)?), Arg::I32(16)],
        )?;
        Ok(cmds)
    }

    pub(super) fn prefix_check_shape(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        t: usize,
        step_row: usize,
    ) -> Result<()> {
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
        Ok(())
    }

    pub(super) fn prefix_scalar_policy(policy: &OriginalMtpFullPolicy) -> OriginalMtpScalarPolicy {
        let kv = &policy.kv;
        OriginalMtpScalarPolicy {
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
        }
    }

    pub(super) fn prefix_addresses(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        t: usize,
        step_row: usize,
    ) -> Result<PrefixAddrs> {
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
        Ok(PrefixAddrs { rin, emb, en, e2, hn, h2, r, mixed, tok, step, pos })
    }

    pub(super) fn prefix_native_embedding(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        retained: &OriginalMtpRetainedPrefix<'ctx>,
        t: usize,
    ) -> Result<Option<OriginalMtpNativeGather<'ctx>>> {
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
        Ok(native_embedding)
    }

    /// Embedding row lookup of the `t` token ids into `emb`, for a device-resident embedding table.
    pub(super) fn prefix_embedding_lookup(
        cmds: &mut Vec<ScalarCommand>,
        embedding: OriginalMtpEmbedding<'_, 'ctx>,
        a: &PrefixAddrs,
        t: usize,
    ) -> Result<()> {
        let eh = embedding.table.handle.ok_or(Error::ContextPoisoned)?;
        match embedding.kind {
            EmbeddingKind::Native { kind, row_bytes, .. } => {
                Self::prefix_lookup_native(cmds, a, (eh.qwen_address(), kind, row_bytes), t)
            }
            EmbeddingKind::Compressed { bits, bias, group, codes, scales, offsets, .. } => {
                let layout = (eh.qwen_address(), codes, if offsets { Some(scales) } else { None });
                Self::prefix_lookup_compressed(cmds, a, (layout, bits, bias, group), t)
            }
        }
    }

    fn prefix_lookup_native(
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (table, kind, row_bytes): (u64, i32, usize),
        t: usize,
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            1,
            0,
            [10, t as u32, 1],
            [32, 1, 1],
            0,
            vec![
                Arg::I32(kind),
                Arg::U64(table),
                Arg::U64(row_bytes as u64),
                Arg::U64(a.tok),
                Arg::I64(2560),
                Arg::U64(a.emb),
            ],
        )
    }

    /// `layout` is `(table address, code bytes, scale bytes when offsets follow)`.
    fn prefix_lookup_compressed(
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        ((table, codes, offsets), bits, bias, group): ((u64, usize, Option<usize>), i32, i32, usize),
        t: usize,
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            0,
            5,
            [10, t as u32, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(table),
                Arg::U64(table + codes as u64),
                Arg::U64(if let Some(scales) = offsets { table + (codes + scales) as u64 } else { 0 }),
                Arg::U64(a.tok),
                Arg::I64(2560),
                Arg::I32(bits),
                Arg::I32(bias),
                Arg::I32(group as i32),
                Arg::U64((2560 / (8 / bits)) as u64),
                Arg::U64((2560 / group) as u64),
                Arg::U64(a.emb),
            ],
        )
    }

    /// RMS norm of `rows` rows of `width` floats (eps 1e-6).
    fn prefix_rms_norm(
        cmds: &mut Vec<ScalarCommand>,
        rows: usize,
        (input, weight, out): (u64, u64, u64),
        width: i32,
    ) -> Result<()> {
        OriginalMtpScalarPrefill::kernel(
            cmds,
            3,
            0,
            [rows as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![Arg::U64(input), Arg::U64(weight), Arg::U64(out), Arg::I32(width), Arg::F32(1e-6)],
        )
    }

    /// Embedding norm and its projection into `e2`; returns the Q8 scratch address.
    pub(super) fn prefix_embedding_branch(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        wh: &[BufferHandle; 11],
        t: usize,
    ) -> Result<u64> {
        let group = 0usize;
        scalar.finite(cmds, a.emb, t * 2560, group, 0)?;
        Self::prefix_rms_norm(cmds, t, (a.emb, wh[0].qwen_address(), a.en), 2560)?;
        scalar.finite(cmds, a.en, t * 2560, group, 1)?;
        let q = scalar.address(15, 8 * 80 * 36)?;
        OriginalMtpScalarPrefill::quant(cmds, a.en, q, t)?;
        scalar.q8_guard(cmds, q, t, group, 2)?;
        OriginalMtpScalarPrefill::project(cmds, wh[1].qwen_address(), q, a.e2, t, 2560)?;
        scalar.finite(cmds, a.e2, t * 2560, group, 2)?;
        Ok(q)
    }

    /// Hidden-state norm and its projection into `h2`, eight columns at a time.
    pub(super) fn prefix_hidden_branch(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        wh: &[BufferHandle; 11],
        (q, t): (u64, usize),
    ) -> Result<()> {
        let group = 0usize;
        Self::prefix_rms_norm(cmds, t, (a.rin, wh[2].qwen_address(), a.hn), 10240)?;
        scalar.finite(cmds, a.hn, t * 10240, group, 3)?;
        for hc in (0..t * 4).step_by(8) {
            let cols = 8.min(t * 4 - hc);
            OriginalMtpScalarPrefill::quant(cmds, a.hn + (hc * 10240) as u64, q, cols)?;
            scalar.q8_guard(cmds, q, cols, group, 4)?;
            OriginalMtpScalarPrefill::project(cmds, wh[3].qwen_address(), q, a.h2 + (hc * 10240) as u64, cols, 2560)?;
        }
        scalar.finite(cmds, a.h2, t * 10240, group, 4)?;
        Ok(())
    }

    /// Residual mix of the two branches, the GR block and the finite guards over its outputs.
    pub(super) fn prefix_mix_and_gr(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        wh: &[BufferHandle; 11],
        (t, policy): (usize, &OriginalMtpScalarPolicy),
    ) -> Result<()> {
        let group = 0usize;
        OriginalMtpScalarPrefill::kernel(
            cmds,
            0,
            4,
            [40, t as u32, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(a.h2), Arg::U64(a.e2), Arg::U64(a.r), Arg::I64(2560), Arg::I32(4)],
        )?;
        scalar.finite(cmds, a.r, t * 10240, group, 5)?;
        scalar.gr(cmds, t, wh, policy)?;
        scalar.finite(cmds, scalar.address(9, t * 16)?, t * 4, group, 6)?;
        scalar.finite(cmds, scalar.address(7, t * 40960)?, t * 10240, group, 6)?;
        scalar.finite(cmds, scalar.address(8, t * 1280)?, t * 320, group, 7)?;
        scalar.finite(cmds, scalar.address(10, t * 16)?, t * 4, group, 7)?;
        scalar.finite(cmds, a.mixed, t * 2560, group, 8)?;
        Ok(())
    }

    /// K and V projections of the mixed state into the current KV cells; returns `(k, v)` addresses.
    pub(super) fn prefix_kv_projection(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (wh, q, t): (&[BufferHandle; 11], u64, usize),
    ) -> Result<(u64, u64)> {
        let group = 0usize;
        OriginalMtpScalarPrefill::quant(cmds, a.mixed, q, t)?;
        scalar.q8_guard(cmds, q, t, group, 9)?;
        let (kc, vc) = scalar.current_kv(ring)?;
        OriginalMtpScalarPrefill::project(cmds, wh[7].qwen_address(), q, kc, t, 512)?;
        scalar.finite(cmds, kc, t * 512, group, 10)?;
        OriginalMtpScalarPrefill::project(cmds, wh[8].qwen_address(), q, vc, t, 512)?;
        scalar.finite(cmds, vc, t * 512, group, 11)?;
        Ok((kc, vc))
    }
}
