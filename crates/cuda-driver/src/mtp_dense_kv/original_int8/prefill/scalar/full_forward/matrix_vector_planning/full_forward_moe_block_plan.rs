//! The MoE and tail blocks of `OriginalMtpFullForward::plan` (STRA-338), recorded in the order of the former single
//! function: router, experts, shared expert and combine; then the final GR, the head and the sampler.

use crate::native_head_dispatch::head_dispatch;
use super::{
    DeviceBuffer, Error, F, ForwardPrefix, FullCommand, LaunchShape, MatVecBuffers, MatVecShape,
    OriginalMtpFullForward, OriginalMtpFullPolicy, Result, SamplerParams, fixed_entry, push, symbols,
};

/// What the coupled sampler needs besides the logits.
struct Coupled {
    logits: u64,
    sub: u64,
    inv: u64,
    j: u8,
    slots: [u64; 5],
}

impl OriginalMtpFullForward<'_> {
    pub(in super::super) fn plan_moe_block(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        self.plan_router(v, p, policy)?;
        self.plan_experts(v, p.mixed, policy)?;
        self.plan_shared(v, p, policy)?;
        self.plan_combine(v, policy)
    }
    pub(in super::super) fn plan_tail_block(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        self.plan_final_gr(v, p, policy)?;
        self.plan_head(v, p)?;
        self.plan_sampler(v, p.step, policy)
    }
    fn plan_router(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let s = *self.shape();
        let router = self.slot(5)?;
        self.mmvf(
            v,
            MatVecBuffers { input: p.mixed, weights: self.role_address(7)?, output: router },
            MatVecShape { columns: s.n, rows: s.experts },
        )?;
        self.finite_tail(v, router, s.experts, 12)?;
        let [ids, probs] = self.slots([7, 6])?;
        self.push_router(v, router, [ids, probs], policy)?;
        self.finite_tail(v, probs, s.experts_used, 13)
    }
    fn push_router(
        &self,
        v: &mut Vec<FullCommand>,
        router: u64,
        outputs: [u64; 2],
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let [ids, probs] = outputs;
        if policy.native_router {
            return push(
                v,
                3,
                0,
                LaunchShape::new([1, 1, 1], [32, 8, 1], 0),
                vec![F::U64(router), F::U64(ids), F::U64(probs)],
            );
        }
        let s = self.shape();
        let shared = (s.experts + s.experts * 8 + s.experts * 4) as u32;
        let args = vec![
            F::U64(router),
            F::I32(1),
            F::I32(s.experts as i32),
            F::I32(s.experts_used as i32),
            F::U64(ids),
            F::U64(probs),
        ];
        let shape = LaunchShape::new([1, 1, 1], [s.experts as u32, 1, 1], shared);
        push(v, 4, policy.legacy_router_mode as usize, shape, args)
    }
    fn plan_experts(&self, v: &mut Vec<FullCommand>, mixed: u64, policy: &OriginalMtpFullPolicy) -> Result<()> {
        let s = *self.shape();
        let expert = self.inner.weights.experts.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        let [a7, a8, a10, a12, a13, a14, a15, a16] = self.slots([7, 8, 10, 12, 13, 14, 15, 16])?;
        let select = vec![
            F::U64(a7),
            F::I32(s.experts_used as i32),
            F::I32(s.experts_used as i32),
            F::U64(expert),
            F::I64(s.expert_blob_bytes() as i64),
            F::U64(a12),
            F::U64(a13),
            F::U64(a14),
            F::U64(a8),
            F::U64(a10),
        ];
        push(v, 0, 0, LaunchShape::new([1, 1, 1], [128, 1, 1], 0), select)?;
        push(
            v,
            1,
            0,
            LaunchShape::new([1, 1, 1], [128, 1, 1], 0),
            vec![F::U64(mixed), F::U64(a15), F::U64(a16), F::I64((s.n / 32) as i64)],
        )?;
        self.plan_s2(v, policy, [a8, a10, a12, a13, a14, a15, a16])?;
        self.plan_expert_down(v, policy, [a8, a12, a13, a14])
    }
    /// Offsets inside the S2 scratch: the Q8_0 rows of the hidden state follow the gate and up rows, and their
    /// scales follow those (34 bytes per 32-value block, plus 16 bytes of padding).
    fn hidden_offsets(&self) -> (usize, usize) {
        let s = self.shape();
        let gate_up = s.experts_used * 2 * s.ff * 4;
        (gate_up, gate_up + s.experts_used * (s.ff / 32) * 34 + 16)
    }
    /// The grouped S2 matrix products of the selected experts and their requantization.
    fn plan_s2(&self, v: &mut Vec<FullCommand>, policy: &OriginalMtpFullPolicy, a: [u64; 7]) -> Result<()> {
        let [_, a10, a12, a13, a14, a15, a16] = a;
        let s = *self.shape();
        let s2 = self.slot(17)?;
        let (quantised_at, scales_at) = self.hidden_offsets();
        let hiddenq = s2 + quantised_at as u64;
        let hscale = s2 + scales_at as u64;
        let (gate_up, hidden, blocks) = (s.experts_used * 2 * s.ff, s.experts_used * s.ff, s.experts_used * s.ff / 32);
        let index = if policy.old_grouped_s2 { 1 } else { 2 };
        let args = vec![
            F::U64(a12),
            F::U64(a13),
            F::U64(a14),
            F::U64(a10),
            F::U64(a15),
            F::U64(a16),
            F::U64(s2),
            F::I32(s.experts_used as i32),
        ];
        // 32 gate or up rows per block, one block row per selected expert.
        let grid = LaunchShape::new([(2 * s.ff / 32) as u32, s.experts_used as u32, 1], [256, 1, 1], 0);
        push(v, 0, index, grid, args)?;
        self.finite_tail(v, s2, gate_up, 14)?;
        push(
            v,
            0,
            3,
            LaunchShape::new([hidden.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
            vec![F::U64(s2), F::I64(hidden as i64)],
        )?;
        self.finite_tail(v, s2, hidden, 15)?;
        let requant = vec![F::U64(s2), F::U64(hiddenq), F::U64(hscale), F::I64(blocks as i64)];
        push(v, 1, 0, LaunchShape::new([blocks.div_ceil(128) as u32, 1, 1], [128, 1, 1], 0), requant)
    }
    fn plan_expert_down(&self, v: &mut Vec<FullCommand>, policy: &OriginalMtpFullPolicy, a: [u64; 4]) -> Result<()> {
        let [a8, a12, a13, a14] = a;
        let s = *self.shape();
        let s2 = self.slot(17)?;
        let (quantised_at, scales_at) = self.hidden_offsets();
        let (hiddenq, hscale) = (s2 + quantised_at as u64, s2 + scales_at as u64);
        let a9 = self.slot(9)?;
        let index = if policy.old_grouped_s2 { 4 } else { 5 };
        let args = vec![F::U64(a12), F::U64(a13), F::U64(a14), F::U64(a8), F::U64(hiddenq), F::U64(hscale), F::U64(a9)];
        // 64 output rows per block.
        let grid = LaunchShape::new([(s.n / 64) as u32, s.experts_used as u32, 1], [256, 1, 1], 0);
        push(v, 0, index, grid, args)?;
        self.finite_tail(v, a9, s.experts_used * s.n, 16)
    }
    fn plan_shared(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        self.plan_shared_input(v, p)?;
        self.plan_shared_gate_up(v, p)?;
        self.plan_shared_down(v, p)?;
        self.plan_shared_scalar(v, p.mixed, policy)
    }
    /// Shared projection consumes original mixed, not its unconditional BF16 image.
    fn plan_shared_input(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>) -> Result<()> {
        let n = self.shape().n;
        let a23 = self.slot(23)?;
        let grid = LaunchShape::new([(n / 256) as u32, 1, 1], [256, 1, 1], 0);
        push(v, 10, 0, grid, vec![F::U64(p.mixed), F::U64(a23), F::I64(n as i64)])?;
        self.quant(v, p.mixed, p.q, n)?;
        self.q8_tail(v, p.q, n, 17)
    }
    fn plan_shared_gate_up(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>) -> Result<()> {
        let (n, ff) = (self.shape().n, self.shape().shared_ff);
        let [a18, a19] = self.slots([18, 19])?;
        self.mmvq(
            v,
            MatVecBuffers { weights: self.role_address(8)?, input: p.q, output: a18 },
            MatVecShape { columns: n, rows: ff },
        )?;
        self.mmvq(
            v,
            MatVecBuffers { weights: self.role_address(9)?, input: p.q, output: a19 },
            MatVecShape { columns: n, rows: ff },
        )?;
        self.finite_tail(v, a18, ff, 18)?;
        self.finite_tail(v, a19, ff, 19)?;
        push(
            v,
            2,
            0,
            LaunchShape::new([(ff / 128) as u32, 1, 1], [128, 1, 1], 0),
            vec![F::U64(a18), F::U64(a19), F::U64(a18), F::I32(ff as i32)],
        )?;
        self.finite_tail(v, a18, ff, 20)
    }
    fn plan_shared_down(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>) -> Result<()> {
        let (n, ff) = (self.shape().n, self.shape().shared_ff);
        let [a18, a11] = self.slots([18, 11])?;
        self.quant(v, a18, p.q, ff)?;
        self.q8_tail(v, p.q, ff, 21)?;
        self.mmvq(
            v,
            MatVecBuffers { weights: self.role_address(10)?, input: p.q, output: a11 },
            MatVecShape { columns: ff, rows: n },
        )?;
        self.finite_tail(v, a11, n, 22)
    }
    fn plan_shared_scalar(&self, v: &mut Vec<FullCommand>, mixed: u64, policy: &OriginalMtpFullPolicy) -> Result<()> {
        let n = self.shape().n;
        let [a11, a22, a23] = self.slots([11, 22, 23])?;
        if policy.native_shared_scalar {
            self.mmvf(
                v,
                MatVecBuffers { input: mixed, weights: self.role_address(11)?, output: a22 },
                MatVecShape { columns: n, rows: 1 },
            )?;
            push(v, 2, 2, LaunchShape::new([1, 1, 1], [1, 1, 1], 0), vec![F::U64(a22)])?;
        } else {
            let args = vec![F::U64(a23), F::U64(self.role_address(11)?), F::U64(a22), F::I32(n as i32)];
            push(v, 2, 1, LaunchShape::new([1, 1, 1], [256, 1, 1], 0), args)?;
        }
        self.finite_tail(v, a22, 1, 23)?;
        let grid = LaunchShape::new([(n / 128) as u32, 1, 1], [128, 1, 1], 0);
        push(v, 2, 3, grid, vec![F::U64(a11), F::U64(a22), F::I32(n as i32)])?;
        self.finite_tail(v, a11, n, 24)
    }
    fn plan_combine(&self, v: &mut Vec<FullCommand>, policy: &OriginalMtpFullPolicy) -> Result<()> {
        let (n, used) = (self.shape().n, self.shape().experts_used);
        let [a9, a6, a11] = self.slots([9, 6, 11])?;
        let combined = self.inner.combined()?;
        let mut args = vec![F::U64(a9), F::U64(a6), F::U64(a11), F::U64(combined)];
        let native = policy.native_combine;
        if native {
            args.extend([F::I64(n as i64), F::I32(used as i32)]);
        } else {
            args.extend([F::I32(n as i32), F::I32(used as i32), F::I32(1)]);
        }
        let (asset, index) = if native { (5, 0) } else { (2, 4) };
        let (grid, block) = if native { (n / 256, 256) } else { (n / 128, 128) };
        push(v, asset, index, LaunchShape::new([grid as u32, 1, 1], [block, 1, 1], 0), args)?;
        self.finite_tail(v, combined, n, 25)
    }
    fn plan_final_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let s = *self.shape();
        self.push_final_gr(v, p.r, policy.native_final_gr)?;
        self.finite_tail(v, p.r, s.hc_width(), 26)?;
        self.final_gr(v, p, policy)?;
        let a24 = self.slot(24)?;
        self.finite_tail(v, a24, s.n, 27)?;
        self.quant(v, a24, p.q, s.n)?;
        self.q8_tail(v, p.q, s.n, 28)
    }
    fn push_final_gr(&self, v: &mut Vec<FullCommand>, r: u64, native: bool) -> Result<()> {
        let s = *self.shape();
        let combined = self.inner.combined()?;
        let a20 = self.slot(20)?;
        let grid = [(s.hc_width() / 256) as u32, 1, 1];
        if native {
            let args = vec![
                F::U64(r),
                F::U64(combined),
                F::U64(a20),
                F::U64(r),
                F::I32(s.n as i32),
                F::I32(s.hc as i32),
                F::F32(0.25),
            ];
            return push(v, 8, 2, LaunchShape::new(grid, [256, 1, 1], 0), args);
        }
        let args =
            vec![F::U64(r), F::U64(combined), F::U64(a20), F::I32(s.n as i32), F::I32(s.hc as i32), F::U64(r)];
        push(v, 9, 0, LaunchShape::new(grid, [256, 1, 1], (4 * s.hc) as u32), args)
    }
    fn plan_head(&self, v: &mut Vec<FullCommand>, p: &ForwardPrefix<'_, '_>) -> Result<()> {
        let w = &self.inner.weights;
        let (name, grid, block, iq) = head_dispatch(w.head_kind, self.shape().n, w.vocab, 1, w.dispatch)?;
        let asset = if iq { 14 } else { 13 };
        let index = fixed_entry(asset, name)?;
        push(v, asset, index, LaunchShape::new(grid, block, 0), self.head_args(p.q, iq)?)?;
        self.finite_tail(v, self.inner.logits()?, w.vocab, 29)
    }
    fn head_args(&self, q: u64, iq: bool) -> Result<Vec<F>> {
        let w = &self.inner.weights;
        let mut args = vec![F::U64(w.head.handle.ok_or(Error::ContextPoisoned)?.qwen_address())];
        let n = self.shape().n;
        if iq {
            args.push(F::U64(crate::native_head_row_bytes(w.head_kind, n)? as u64));
        }
        args.extend([F::U64(q), F::U64(self.inner.logits()?), F::I32(n as i32), F::I32(w.vocab as i32)]);
        if iq {
            args.push(F::I32(1));
        }
        Ok(args)
    }
    fn plan_sampler(&self, v: &mut Vec<FullCommand>, step: u64, policy: &OriginalMtpFullPolicy) -> Result<()> {
        match policy.coupled_j {
            Some(j) => self.plan_coupled(v, step, j),
            None => self.plan_greedy(v),
        }
    }
    fn plan_coupled(&self, v: &mut Vec<FullCommand>, step: u64, j: u8) -> Result<()> {
        let o = &self.inner;
        if !o.coupled || j >= 8 {
            return Err(Error::InvalidQwenShape);
        }
        let w = &o.weights;
        let handle = |f: &DeviceBuffer<'_>| f.handle.ok_or(Error::ContextPoisoned).map(|h| h.qwen_address());
        let sub = w.subset.as_ref().map(|(f, _)| handle(f)).transpose()?.unwrap_or(0);
        let inv = w.subset.as_ref().map(|(_, i)| handle(i)).transpose()?.unwrap_or(0);
        let slots = self.slots([28, 29, 30, 34, 35])?;
        let coupled = Coupled { logits: o.logits()?, sub, inv, j, slots };
        self.push_coupled_filter(v, &coupled)?;
        self.push_coupled_blocks(v, &coupled)?;
        self.push_coupled_merge(v, &coupled, step)
    }
    fn push_coupled_filter(&self, v: &mut Vec<FullCommand>, c: &Coupled) -> Result<()> {
        let w = &self.inner.weights;
        let args = vec![
            F::U64(c.logits),
            F::I32(w.vocab as i32),
            F::U64(c.inv),
            F::I32(w.id_vocab as i32),
            F::U64(c.slots[0]),
            F::U64(c.slots[1]),
            F::I32(4096),
            F::I32(c.j as i32),
        ];
        push(v, 20, 2, LaunchShape::new([1, 1, 1], [1024, 1, 1], (w.vocab.div_ceil(32) * 4) as u32), args)
    }
    fn push_coupled_blocks(&self, v: &mut Vec<FullCommand>, c: &Coupled) -> Result<()> {
        let w = &self.inner.weights;
        let blocks = w.vocab.div_ceil(4096);
        let kpart = w.vocab.min(64);
        let args = vec![
            F::U64(c.logits),
            F::I32(w.vocab as i32),
            F::U64(0),
            F::I32(0),
            F::Params(SamplerParams::default()),
            F::I32(kpart as i32),
            F::I32(blocks as i32),
            F::U64(c.slots[2]),
        ];
        push(v, 20, 0, LaunchShape::new([blocks as u32, 1, 1], [128, 1, 1], 0), args)
    }
    fn push_coupled_merge(&self, v: &mut Vec<FullCommand>, c: &Coupled, step: u64) -> Result<()> {
        let w = &self.inner.weights;
        let blocks = w.vocab.div_ceil(4096);
        let kpart = w.vocab.min(64);
        let args = vec![
            F::U64(c.slots[2]),
            F::I32(blocks as i32),
            F::I32(w.vocab as i32),
            F::I32(kpart as i32),
            F::U64(c.slots[0]),
            F::U64(step),
            F::U64(c.sub),
            F::U64(c.slots[1]),
            F::I32(4096),
            F::I32(c.j as i32),
            F::U64(c.slots[3]),
            F::U64(c.slots[4]),
        ];
        push(v, 20, 3, LaunchShape::new([1, 1, 1], [32, 1, 1], 0), args)
    }
    fn plan_greedy(&self, v: &mut Vec<FullCommand>) -> Result<()> {
        let o = &self.inner;
        let mut greedy = SamplerParams::default();
        greedy.greedy = true;
        greedy.temperature = 0.0;
        let chain_head = crate::original_verify::chain::flags().head;
        let logits = o.logits()?;
        let [top, prob] = self.slots([34, 35])?;
        let vocab = F::I32(o.weights.vocab as i32);
        let (asset, index) = if chain_head { (symbols::CHAIN_ASSET, symbols::CHAIN_SAMPLER_GREEDY) } else { (15, 0) };
        let sample =
            vec![F::U64(logits), vocab, F::U64(0), F::I32(0), F::Params(greedy), F::I32(0), F::I32(0), F::U64(top)];
        push(v, asset, index, LaunchShape::new([1, 1, 1], [1024, 1, 1], 0), sample)?;
        let (asset, index) = if chain_head { (symbols::CHAIN_ASSET, symbols::CHAIN_ROW_TOP_PROB) } else { (12, 0) };
        let rows = vec![F::U64(logits), F::I32(o.weights.vocab as i32), F::U64(top), F::U64(prob)];
        push(v, asset, index, LaunchShape::new([1, 1, 1], [1024, 1, 1], 0), rows)?;
        self.push_subset_map(v, top)
    }
    fn push_subset_map(&self, v: &mut Vec<FullCommand>, top: u64) -> Result<()> {
        let Some((forward, _)) = &self.inner.weights.subset else {
            return Ok(());
        };
        let forward = forward.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        push(v, 12, 1, LaunchShape::new([1, 1, 1], [64, 1, 1], 0), vec![F::U64(top), F::U64(forward), F::I32(1)])
    }
}
