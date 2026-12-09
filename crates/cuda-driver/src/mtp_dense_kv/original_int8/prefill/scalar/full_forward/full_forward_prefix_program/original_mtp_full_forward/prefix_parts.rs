//! Phases of `OriginalMtpFullForward::prefix_commands`, split out by STRA-338 (size). Each helper keeps the
//! original statement order, so the command list and the error precedence are unchanged.

use super::{
    Arg, BufferHandle, DeviceBuffer, DraftKvPolicy, Error, LaunchShape, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW,
    MtpOriginalInt8, OriginalMtpEmbedding, OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpNativeGather,
    OriginalMtpRetainedPrefix, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, POS_ROW_BYTES, PrefixEmbedding,
    ProjectionBuffers, Rc, Result, ScalarCommand, checked, role_extents, validate_scalar_prefix,
};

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
        let extents = role_extents(&scalar.shape);
        for i in 0..11 {
            checked(scalar.context, wr[i], extents[i])?;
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
            Self::prefix_reject_ring_overlap(ring, h, b.bytes)?;
        }
        Ok(())
    }

    pub(in super::super) fn prefix_reject_ring_overlap(
        ring: &MtpOriginalInt8<'ctx>,
        h: BufferHandle,
        bytes: usize,
    ) -> Result<()> {
        for output in ring.buffers()?.iter().flatten() {
            if h.overlaps(bytes, output.handle.ok_or(Error::ContextPoisoned)?, output.bytes) {
                return Err(Error::OutputAliasesInput);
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
            LaunchShape::new([1, 1, 1], [256, 1, 1], 0),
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
        let [rin, emb, en, e2, hn, h2, r, mixed, tok] = Self::prefix_scalar_addresses(scalar, t)?;
        let step = self.inner.address(31)? + (step_row * 16) as u64;
        let pos = self.inner.address(32)? + (step_row * POS_ROW_BYTES) as u64;
        Ok(PrefixAddrs { rin, emb, en, e2, hn, h2, r, mixed, tok, step, pos })
    }

    /// `[rin, emb, en, e2, hn, h2, r, mixed, tok]` scratch addresses of the scalar owner.
    fn prefix_scalar_addresses(scalar: &OriginalMtpScalarPrefill<'ctx>, t: usize) -> Result<[u64; 9]> {
        let (n4, hw4) = (4 * scalar.shape.n, 4 * scalar.shape.hc_width());
        Ok([
            scalar.address(0, t * hw4)?,
            scalar.address(2, t * n4)?,
            scalar.address(3, t * n4)?,
            scalar.address(4, t * n4)?,
            scalar.address(5, t * hw4)?,
            scalar.address(6, t * hw4)?,
            scalar.address(1, t * hw4)?,
            scalar.address(11, t * n4)?,
            scalar.address(12, t * 4)?,
        ])
    }

    /// The native gather plan (mapped embedding) or the device row lookup commands.
    pub(super) fn prefix_embeddings(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        retained: &OriginalMtpRetainedPrefix<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        embedding: Option<OriginalMtpEmbedding<'_, 'ctx>>,
        (a, t): (&PrefixAddrs, usize),
    ) -> Result<Option<OriginalMtpNativeGather<'ctx>>> {
        let native_embedding = Self::prefix_native_embedding(scalar, retained, t)?;
        if let Some(embedding) = embedding {
            Self::prefix_embedding_lookup(cmds, embedding, a, t)?;
        }
        Ok(native_embedding)
    }

    /// The hidden branch, the residual mix with the GR block and their finite guards.
    pub(super) fn prefix_mix_inputs(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        (a, wh): (&PrefixAddrs, &[BufferHandle; 11]),
        (q, t, policy): (u64, usize, &OriginalMtpScalarPolicy),
    ) -> Result<()> {
        Self::prefix_hidden_branch(scalar, cmds, a, wh, (q, t))?;
        Self::prefix_mix_and_gr(scalar, cmds, a, wh, (t, policy))
    }

    fn prefix_native_embedding(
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
                h.checked_subspan(scratch.bytes, scalar.layout.offsets[2], t * 4 * scalar.shape.n)?,
                t,
            )?);
        }
        Ok(native_embedding)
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
            LaunchShape::new([rows as u32, 1, 1], [1024, 1, 1], 0),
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
        let n = scalar.shape.n;
        scalar.finite(cmds, a.emb, t * n, 0)?;
        Self::prefix_rms_norm(cmds, t, (a.emb, wh[0].qwen_address(), a.en), n as i32)?;
        scalar.finite(cmds, a.en, t * n, 1)?;
        let q = scalar.address(15, 8 * (n / 32) * 36)?;
        OriginalMtpScalarPrefill::quant(cmds, a.en, q, (t, n))?;
        scalar.q8_guard(cmds, q, t, 2)?;
        let weights = ProjectionBuffers { weight: wh[1].qwen_address(), quantised: q, output: a.e2 };
        OriginalMtpScalarPrefill::project(cmds, weights, &scalar.shape, (t, n))?;
        scalar.finite(cmds, a.e2, t * n, 2)?;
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
        let (n, hw, hc_count) = (scalar.shape.n, scalar.shape.hc_width(), scalar.shape.hc);
        Self::prefix_rms_norm(cmds, t, (a.rin, wh[2].qwen_address(), a.hn), hw as i32)?;
        scalar.finite(cmds, a.hn, t * hw, 3)?;
        for hc in (0..t * hc_count).step_by(8) {
            let cols = 8.min(t * hc_count - hc);
            OriginalMtpScalarPrefill::quant(cmds, a.hn + (hc * n * 4) as u64, q, (cols, n))?;
            scalar.q8_guard(cmds, q, cols, 4)?;
            let output = a.h2 + (hc * n * 4) as u64;
            let weights = ProjectionBuffers { weight: wh[3].qwen_address(), quantised: q, output };
            OriginalMtpScalarPrefill::project(cmds, weights, &scalar.shape, (cols, n))?;
        }
        scalar.finite(cmds, a.h2, t * hw, 4)?;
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
        let (n, hw, hc) = (scalar.shape.n, scalar.shape.hc_width(), scalar.shape.hc);
        OriginalMtpScalarPrefill::kernel(
            cmds,
            0,
            4,
            LaunchShape::new([(hw / 256) as u32, t as u32, 1], [256, 1, 1], 0),
            vec![Arg::U64(a.h2), Arg::U64(a.e2), Arg::U64(a.r), Arg::I64(n as i64), Arg::I32(hc as i32)],
        )?;
        scalar.finite(cmds, a.r, t * hw, 5)?;
        scalar.gr(cmds, t, wh, policy)?;
        Self::prefix_gr_guards(scalar, cmds, a.mixed, t)
    }

    /// Finite guards over the GR outputs and the mixed state.
    fn prefix_gr_guards(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        mixed: u64,
        t: usize,
    ) -> Result<()> {
        let (n, hw, lr, hc) = (scalar.shape.n, scalar.shape.hc_width(), scalar.shape.hc_lr, scalar.shape.hc);
        scalar.finite(cmds, scalar.address(9, t * 4 * hc)?, t * hc, 6)?;
        scalar.finite(cmds, scalar.address(7, t * 4 * hw)?, t * hw, 6)?;
        scalar.finite(cmds, scalar.address(8, t * 4 * lr)?, t * lr, 7)?;
        scalar.finite(cmds, scalar.address(10, t * 4 * hc)?, t * hc, 7)?;
        scalar.finite(cmds, mixed, t * n, 8)
    }

    /// K and V projections of the mixed state into the current KV cells; returns `(k, v)` addresses.
    pub(super) fn prefix_kv_projection(
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        cmds: &mut Vec<ScalarCommand>,
        a: &PrefixAddrs,
        (wh, q, t): (&[BufferHandle; 11], u64, usize),
    ) -> Result<(u64, u64)> {
        let (n, kv) = (scalar.shape.n, scalar.shape.kv_width());
        OriginalMtpScalarPrefill::quant(cmds, a.mixed, q, (t, n))?;
        scalar.q8_guard(cmds, q, t, 9)?;
        let (kc, vc) = scalar.current_kv(ring)?;
        let key = ProjectionBuffers { weight: wh[7].qwen_address(), quantised: q, output: kc };
        OriginalMtpScalarPrefill::project(cmds, key, &scalar.shape, (t, kv))?;
        scalar.finite(cmds, kc, t * kv, 10)?;
        let value = ProjectionBuffers { weight: wh[8].qwen_address(), quantised: q, output: vc };
        OriginalMtpScalarPrefill::project(cmds, value, &scalar.shape, (t, kv))?;
        scalar.finite(cmds, vc, t * kv, 11)?;
        Ok((kc, vc))
    }
}
