//! Plans the commands of one draft step of OriginalMtpFullForward in the order of the former single function:
//! validation, then the attention block (Q, RoPE, windowed attention, gate, residual); MoE and tail are a sibling.

use super::super::DraftShape;
use super::{
    CHUNKS, DraftKvPolicy, Error, F, ForwardPrefix, FullCommand, LaunchShape, MatVecBuffers, MatVecShape,
    OriginalMtpFullForward, OriginalMtpFullPolicy, Result, SCRATCH_FLOATS, daily_mtp, fixed_entry, push, symbols,
    validate_scalar_prefix,
};

/// The scratch addresses the attention block shares.
struct PlanBufs {
    qfull: u64,
    qcur: u64,
    attn: u64,
    gated: u64,
    bo: u64,
}

impl OriginalMtpFullForward<'_> {
    pub(in super::super) fn plan(
        &self,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<Vec<FullCommand>> {
        self.validate_plan(p, policy)?;
        let mut v = Vec::new();
        v.try_reserve_exact(110).map_err(|_| Error::HostAllocation)?;
        self.plan_attention_block(&mut v, p, policy)?;
        self.plan_moe_block(&mut v, p, policy)?;
        self.plan_tail_block(&mut v, p, policy)?;
        Ok(v)
    }
    fn validate_plan(&self, p: &ForwardPrefix<'_, '_>, policy: &OriginalMtpFullPolicy) -> Result<()> {
        self.inner.validate(p.scalar.context)?;
        validate_scalar_prefix(p.scalar)?;
        p.ring.validate_context(p.scalar.context)?;
        if policy.legacy_router_mode > 2 {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    pub(in super::super) fn slot(&self, i: usize) -> Result<u64> {
        self.inner.address(i)
    }
    /// The addresses of several scratch slots, resolved in the order given.
    pub(in super::super) fn slots<const N: usize>(&self, ids: [usize; N]) -> Result<[u64; N]> {
        let mut out = [0; N];
        for (k, i) in ids.into_iter().enumerate() {
            out[k] = self.inner.address(i)?;
        }
        Ok(out)
    }
    pub(in super::super) fn role_address(&self, i: usize) -> Result<u64> {
        Ok(self.inner.weights.roles[i].handle.ok_or(Error::ContextPoisoned)?.qwen_address())
    }
    fn plan_attention_block(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let b = self.plan_q(v, p)?;
        self.plan_rope(v, &b, p.pos, &policy.kv)?;
        self.plan_attention(v, p, &b)?;
        self.plan_gate_out(v, p, &b)?;
        self.plan_residual(v, p, policy, &b)
    }
    /// Prefix quantized mixed remains live: Q uses same Q8 image as K and V. Original Q split is 24 distinct width256
    /// rows, equivalent to its 2D D2D.
    fn plan_q(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>) -> Result<PlanBufs> {
        let [qfull, qcur, attn, gated, bo] = self.slots([0, 1, 2, 3, 4])?;
        let b = PlanBufs { qfull, qcur, attn, gated, bo };
        // Native Q8_0 body is shared with prefix's literal MMVQ module; its command
        // is retained in ForwardProgram, not submitted through an old default API.
        // Slot0 below is a full native MMVQ asset; explicit input/output geometry.
        let qweight = self.role_address(0)?;
        let qentry = fixed_entry(13, "head_n8_s0")?;
        let s = *self.shape();
        let q = vec![F::U64(qweight), F::U64(p.q), F::U64(qfull), F::I32(s.n as i32), F::I32(s.query_rows() as i32)];
        push(v, 13, qentry, LaunchShape::new([s.query_rows() as u32, 1, 1], [32, 4, 1], 0), q)?;
        self.finite_tail(v, qfull, s.query_rows(), 0)?;
        // Copy commands remain distinct byte transports (one row per head); their
        // execution is interleaved in ForwardProgram immediately before Q norm.
        let norm_entry = 0;
        let norm =
            vec![F::U64(qcur), F::U64(self.role_address(1)?), F::U64(qcur), F::I32(s.head_dim as i32), F::F32(1e-6)];
        push(v, 16, norm_entry, LaunchShape::new([s.heads as u32, 1, 1], [256, 1, 1], 0), norm)?;
        self.finite_tail(v, qcur, s.attention_width(), 1)?;
        Ok(b)
    }
    fn reject_unsupported_kv(kv: &DraftKvPolicy) -> Result<()> {
        if kv.disabled
            || kv.hybrid
            || kv.rotated
            || kv.q4
            || kv.alternate_f16
            || kv.mode != 0
            || kv.rope_table_enabled
            || kv.multimodal_positions
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
    fn plan_rope(&self, v: &mut Vec<FullCommand>, b: &PlanBufs, pos: u64, kv: &DraftKvPolicy) -> Result<()> {
        Self::reject_unsupported_kv(kv)?;
        let qcur = b.qcur;
        let s = *self.shape();
        let rope = vec![
            F::U64(qcur),
            F::U64(qcur),
            F::I32(s.heads as i32),
            F::I32(s.head_dim as i32),
            F::I32(64),
            F::F32(kv.theta_scale),
            F::F32(kv.freq_scale),
            F::F32(kv.corr_low),
            F::F32(kv.corr_high),
            F::F32(kv.ext_factor),
            F::F32(kv.mscale),
            F::U64(pos),
            F::U64(0),
            F::Words3([0; 3]),
        ];
        push(v, 16, 1, LaunchShape::new([4, s.heads as u32, 1], [32, 1, 1], 0), rope)?;
        self.finite_tail(v, qcur, s.attention_width(), 2)
    }
    /// The widths of the served model's draft layer.
    pub(in super::super) fn shape(&self) -> &DraftShape {
        &self.inner.shape
    }
    /// Original window_ids on actual private step, followed by same INT8 decode chunk and merge entries. Ring owns
    /// pools/table/ident/scratch throughout. The window command uses the ring's actual KV module in the captured
    /// program.
    fn plan_attention(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, b: &PlanBufs) -> Result<()> {
        let (pa, pm, pl, ident) = self.inner.attention(p.ring)?;
        let chain_mtp = crate::original_verify::chain::flags().mtp;
        // the Original's chunk kernel in both modes (the load-hoisted variant measured no faster); only the merge
        // changes
        let daily = daily_mtp();
        self.push_chunk(v, p, (b.qcur, [pa, pm, pl, ident], daily))?;
        Self::push_merge(v, p.step, b.attn, [pa, pm, pl], (daily, chain_mtp, self.shape().heads))?;
        self.finite_tail(v, b.attn, self.shape().attention_width(), 3)
    }
    fn push_chunk(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, io: (u64, [u64; 4], bool)) -> Result<()> {
        let (qcur, window, daily) = io;
        let [pa, pm, pl, ident] = window;
        let ring = [p.ring.address(0)?, p.ring.address(1)?, p.ring.address(2)?, p.ring.address(3)?, p.ring.address(4)?];
        let args = vec![
            F::U64(qcur),
            F::U64(ring[0]),
            F::U64(ring[1]),
            F::U64(ring[2]),
            F::U64(ring[3]),
            F::U64(ring[4]),
            F::U64(ident),
            F::U64(p.step),
            F::I32(self.shape().kv_heads as i32),
            F::I32(4),
            F::F32(1.0 / (self.shape().head_dim as f32).sqrt()),
            F::U64(pa),
            F::U64(pm),
            F::U64(pl),
            F::I32(CHUNKS as i32),
            F::I32(32768),
            F::I64(SCRATCH_FLOATS as i64),
        ];
        let (asset, index) = if daily { (symbols::DAILY_ASSET, symbols::DAILY_CHUNK) } else { (19, 0) };
        let grid = LaunchShape::new([CHUNKS as u32, self.shape().kv_heads as u32, 1], [256, 1, 1], 0);
        push(v, asset, index, grid, args)
    }
    /// `flags` are the daily and chain selections and the number of heads, one merge block each.
    fn push_merge(
        v: &mut Vec<FullCommand>,
        step: u64,
        attn: u64,
        window: [u64; 3],
        flags: (bool, bool, usize),
    ) -> Result<()> {
        let (daily, chain_mtp, heads) = flags;
        let (asset, index) = if daily {
            (symbols::DAILY_ASSET, symbols::DAILY_MERGE_V2)
        } else if chain_mtp {
            (symbols::CHAIN_ASSET, symbols::CHAIN_QSA_MERGE_N)
        } else {
            (19, 1)
        };
        let args = Self::merge_args(step, attn, window, (daily, chain_mtp));
        push(v, asset, index, LaunchShape::new([heads as u32, 1, 1], [256, 1, 1], 0), args)
    }
    fn merge_args(step: u64, attn: u64, window: [u64; 3], flags: (bool, bool)) -> Vec<F> {
        let [pa, pm, pl] = window;
        let (n, scratch) = (F::I32(CHUNKS as i32), F::I64(SCRATCH_FLOATS as i64));
        if flags.0 {
            // merge_v2 takes the step words after n_chunks: (acc, m, l, n_chunks, steps, attn, stride)
            return vec![F::U64(pa), F::U64(pm), F::U64(pl), n, F::U64(step), F::U64(attn), scratch];
        }
        let mut args = vec![F::U64(pa), F::U64(pm), F::U64(pl), n, F::U64(attn), scratch];
        if flags.1 {
            args.push(F::U64(step)); // the row's step words: n_ids bounds the merge to the chunks that hold cells
        }
        args
    }
    fn plan_gate_out(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>, b: &PlanBufs) -> Result<()> {
        let s = *self.shape();
        let (heads, head_dim, width) = (s.heads, s.head_dim, s.attention_width());
        let gate =
            vec![F::U64(b.attn), F::U64(b.qfull), F::U64(b.gated), F::I32(heads as i32), F::I32(head_dim as i32)];
        push(v, 11, 0, LaunchShape::new([heads as u32, 1, 1], [256, 1, 1], 0), gate)?;
        self.finite_tail(v, b.gated, width, 4)?;
        self.quant(v, b.gated, p.q, width)?;
        self.q8_tail(v, p.q, width, 5)?;
        self.mmvq(
            v,
            MatVecBuffers { weights: self.role_address(2)?, input: p.q, output: b.bo },
            MatVecShape { columns: width, rows: s.n },
        )?;
        self.finite_tail(v, b.bo, s.n, 6)
    }
    fn plan_residual(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
        b: &PlanBufs,
    ) -> Result<()> {
        self.mlp_gr(v, p, b.bo, policy)?;
        let s = *self.shape();
        let hw = s.hc_width();
        self.finite_tail(v, p.r, hw, 7)?;
        self.finite_tail(v, p.scalar.address(7, p.scalar.max_t * 4 * hw)?, hw, 8)?;
        self.finite_tail(v, p.scalar.address(8, p.scalar.max_t * 4 * s.hc_lr)?, s.hc_lr, 9)?;
        self.finite_tail(v, self.slot(20)?, s.hc, 10)?;
        self.finite_tail(v, p.mixed, s.n, 11)
    }
}
