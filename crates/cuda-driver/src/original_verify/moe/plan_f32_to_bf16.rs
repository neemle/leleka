//! Planner of the MoE front end: f32 to bf16 conversion, router logits with top-10 selection (batched or per row),
//! and the shared expert (conversion, projections, SwiGLU, gate scalar).

use super::{
    A, ArenaMap, Bf16GemvExtents, E_NATIVE_SWIGLU, E_QUANTIZE_Q8_1, E_ROUTE, E_ROUTER_TOP10, E_SCALAR_GATE,
    E_SCALE_ROWS, E_SIGMOID, E_SIGMOID_MULTI, E_TO_BF16, ELEMENT, Error, HEAD_IQ_EXPERT, Launch, LaunchExtent,
    MmvqExtents, MoeKnobs, MoeLayerAddrs, OriginalVerifyGeometry, ROUTER, ROUTER_LEGACY, Result, Rows, SHARED,
    StridedRows, align256, check_rows, f32s, items, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1, proj,
};

/// `f32_to_bf16_bulk(x, y, count)`: `to_bf16_kernel<<<ceil(count/256), 256>>>(x, y, count)`.
pub(super) fn plan_f32_to_bf16(x: u64, y: u64, count: usize) -> Result<Launch> {
    Launch::new(
        &ELEMENT,
        E_TO_BF16,
        LaunchExtent::new([count.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
        vec![A::P(x), A::P(y), A::I64(count as i64)],
    )
}

// ---------------------------------------------------------------------------------------------
// router
// ---------------------------------------------------------------------------------------------

/// `route<<<tokens, (32, 8)>>>(logits, ids, weights)` (`native_router_top10(_multi)`).
pub(super) fn plan_route(logits: u64, ids: u64, weights: u64, tokens: usize) -> Result<Launch> {
    Launch::new(
        &ROUTER,
        E_ROUTE,
        LaunchExtent::new([tokens as u32, 1, 1], [32, 8, 1], 0),
        vec![A::P(logits), A::P(ids), A::P(weights)],
    )
}

/// The rows of a group and whether the recorder plans them in the batched decode form (`dec_batch`; for the router
/// also `n > 1` and the native router).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchedRows {
    pub rows: Rows,
    pub batched: bool,
}
impl BatchedRows {
    /// The `rows` of a group planned batched or per row.
    #[inline]
    pub(crate) const fn new(rows: Rows, batched: bool) -> Self {
        Self { rows, batched }
    }
}

/// The router of a group: Router logits and top-10 for rows `[tb, te)`.
///
/// `batched` is the recorder's `dec_batch && n > 1 && native_router` (NE == 512, K == 10): ONE logits GEMV
/// reading the weight once (`bf16_gemv_fp32_mmvf_multi`) and one top-10 launch. Otherwise each row runs
/// `moe_route`: `bf16_gemv_fp32_mmvf` (under `--native-bf16`; without it the Original converts the activation
/// with `f32_to_bf16_bulk` and runs `bf16_gemv_split`, which has no sealed owner) and `native_router_top10`,
/// or the generic `router_top10_kernel<<<1, 512, 6656>>>` when the native router is off.
pub(crate) fn plan_router(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    router: u64,
    group: BatchedRows,
) -> Result<Vec<Launch>> {
    let BatchedRows { rows, batched } = group;
    let n = check_rows(g, rows)?;
    let (n_embd, ne, k, tb) = (g.n, g.experts, g.k, rows.begin);
    if !is_compiled_selection(ne, k) {
        return unavailable!("router", "no kernel set has this expert count and number of experts used");
    }
    let spans = RouterSpans { arena, n_embd, ne, k };
    if batched {
        return router_batched(&spans, knobs, router, (tb, n));
    }
    if !knobs.native_bf16 {
        return unavailable!(
            "router",
            "per-row routing without --native-bf16 needs f32_to_bf16_bulk + bf16_gemv_split, which has no sealed owner"
        );
    }
    let mut out = Vec::with_capacity(2 * n);
    for t in rows.begin..rows.end {
        router_row(&spans, knobs, router, t, &mut out)?;
    }
    Ok(out)
}

/// Whether a compiled kernel set routes `experts_used` of `experts`.
fn is_compiled_selection(experts: usize, experts_used: usize) -> bool {
    let pair = (experts, experts_used);
    leleka_model_profile::KERNEL_SETS.iter().map(|set| set.geometry.dims()).any(|d| (d.experts, d.experts_used) == pair)
}

/// The arena spans of the router's activations, logits, ids and weights for `c` rows from row `t`.
struct RouterSpans<'a> {
    arena: &'a dyn ArenaMap,
    n_embd: usize,
    ne: usize,
    k: usize,
}

impl RouterSpans<'_> {
    fn mixed(&self, t: usize, c: usize) -> Result<u64> {
        f32s(self.arena, "mixed", t * self.n_embd, c * self.n_embd)
    }
    fn logits(&self, t: usize, c: usize) -> Result<u64> {
        f32s(self.arena, "logits", t * self.ne, c * self.ne)
    }
    fn ids(&self, t: usize, c: usize) -> Result<u64> {
        items(self.arena, "ids", t * self.k, c * self.k, 4)
    }
    fn weights(&self, t: usize, c: usize) -> Result<u64> {
        f32s(self.arena, "w", t * self.k, c * self.k)
    }
}

/// ONE logits GEMV reading the weight once for the `n` rows from `tb`, and one top-10 launch.
fn router_batched(
    spans: &RouterSpans<'_>,
    knobs: &MoeKnobs,
    router: u64,
    (tb, n): (usize, usize),
) -> Result<Vec<Launch>> {
    if n < 2 || !knobs.native_router {
        return Err(Error::InvalidQwenShape);
    }
    let (n_embd, ne) = (spans.n_embd, spans.ne);
    let (x, y) = (spans.mixed(tb, n)?, spans.logits(tb, n)?);
    Ok(vec![
        plan_bf16_gemv(
            StridedRows::new(x, n_embd),
            router,
            StridedRows::new(y, ne),
            Bf16GemvExtents::new(n_embd, ne, n),
        )?,
        plan_route(y, spans.ids(tb, n)?, spans.weights(tb, n)?, n)?,
    ])
}

/// `moe_route` of row `t`: the logits GEMV, then the native top-10 or the generic `router_top10_kernel`.
fn router_row(spans: &RouterSpans<'_>, knobs: &MoeKnobs, router: u64, t: usize, out: &mut Vec<Launch>) -> Result<()> {
    let (n_embd, ne) = (spans.n_embd, spans.ne);
    let (x, y) = (spans.mixed(t, 1)?, spans.logits(t, 1)?);
    out.push(plan_bf16_gemv(
        StridedRows::new(x, n_embd),
        router,
        StridedRows::new(y, ne),
        Bf16GemvExtents::new(n_embd, ne, 1),
    )?);
    if knobs.native_router {
        out.push(plan_route(y, spans.ids(t, 1)?, spans.weights(t, 1)?, 1)?);
    } else {
        out.push(router_top10_generic(spans, y, t)?);
    }
    Ok(())
}

/// The generic `router_top10_kernel` launch of row `t` over the logits `y`.
fn router_top10_generic(spans: &RouterSpans<'_>, y: u64, t: usize) -> Result<Launch> {
    let (ne, k) = (spans.ne, spans.k);
    // router_top10(logits, 1, NE, K, ids, weights): threads = min(NE, 512) rounded to a warp,
    // smem = taken (NE rounded to 16) + NE doubles + NE floats.
    let smem = ((ne + 15) & !15) + ne * 8 + ne * 4;
    let threads = ((ne.min(512) + 31) & !31) as u32;
    let (ids, weights) = (spans.ids(t, 1)?, spans.weights(t, 1)?);
    let args = vec![A::P(y), A::I32(1), A::I32(ne as i32), A::I32(k as i32), A::P(ids), A::P(weights)];
    Launch::new(&ROUTER_LEGACY, E_ROUTER_TOP10, LaunchExtent::new([1, 1, 1], [threads, 1, 1], smem as u32), args)
}

// ---------------------------------------------------------------------------------------------
// shared expert
// ---------------------------------------------------------------------------------------------

/// The shared expert of a group: `f32_to_bf16_bulk` of the rows, then `shared_expert_multi(n, xm, sh_bf16,
/// nsw, ffn_gate_inp_shexp, sh_gate, sh_up, sh_g, shared, N, n_ff)`. `dec_batch` is `STRATA_DEC_BATCH`: one
/// contiguous conversion and (under `--native-bf16-extra`, n > 1) one gate GEMV + one sigmoid launch.
pub(crate) fn plan_shared_expert(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    w: &MoeLayerAddrs,
    group: BatchedRows,
) -> Result<Vec<Launch>> {
    let BatchedRows { rows, batched: dec_batch } = group;
    let n = check_rows(g, rows)?;
    let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
    let xm = f32s(arena, "mixed", tb * n_embd, n * n_embd)?;
    let tiny = super::super::chain::flags().tiny;
    let p = SharedExpert { arena, knobs, w, n, n_embd, n_ff, tb, tiny, dec_batch, xm };
    let mut out = Vec::new();
    p.convert_to_bf16(rows, &mut out)?;
    let (gscalar, shared) = p.project(&mut out)?;
    p.gate_scalar(gscalar, &mut out)?;
    p.scale_rows(shared, gscalar, &mut out)?;
    Ok(out)
}

/// The shared expert of one group: what its launches read, in the order `plan_shared_expert` plans them.
struct SharedExpert<'a> {
    arena: &'a dyn ArenaMap,
    knobs: &'a MoeKnobs,
    w: &'a MoeLayerAddrs,
    n: usize,
    n_embd: usize,
    n_ff: usize,
    tb: usize,
    tiny: bool,
    dec_batch: bool,
    xm: u64,
}

impl SharedExpert<'_> {
    fn bf16(&self, t: usize, c: usize) -> Result<u64> {
        items(self.arena, "sh_bf16", t * self.n_embd, c * self.n_embd, 2)
    }

    /// `sh_bf16` is read only by the scalar gate that runs without --native-bf16-extra.
    fn convert_to_bf16(&self, rows: Rows, out: &mut Vec<Launch>) -> Result<()> {
        let (n, n_embd, tb) = (self.n, self.n_embd, self.tb);
        if self.tiny && self.knobs.native_bf16_extra {
        } else if self.dec_batch {
            out.push(plan_f32_to_bf16(self.xm, self.bf16(tb, n)?, n * n_embd)?);
        } else {
            for t in rows.begin..rows.end {
                out.push(plan_f32_to_bf16(f32s(self.arena, "mixed", t * n_embd, n_embd)?, self.bf16(t, 1)?, n_embd)?);
            }
        }
        Ok(())
    }

    /// shared_expert_multi: the gate/up projections, SwiGLU and the down projection; returns the gate scalar and
    /// output spans. `nw.q8_1 = xq_`: first the n activation rows (N values), then the n activated gate rows
    /// (n_ff values)
    fn project(&self, out: &mut Vec<Launch>) -> Result<(u64, u64)> {
        let (arena, w, dispatch) = (self.arena, self.w, self.knobs.dispatch);
        let (n, n_embd, n_ff, tb) = (self.n, self.n_embd, self.n_ff, self.tb);
        let xq = arena.span("xq", 0, n * proj::q8_1_row_bytes(n_embd.max(n_ff)))?;
        let gate = f32s(arena, "sh_gate", tb * n_ff, n * n_ff)?;
        let up = f32s(arena, "sh_up", tb * n_ff, n * n_ff)?;
        let gscalar = f32s(arena, "sh_g", tb, n)?;
        let shared = f32s(arena, "shared", tb * n_embd, n * n_embd)?;
        out.push(plan_quantize_q8_1(self.xm, xq, n_embd, n)?);
        out.push(plan_mmvq(&w.gate_shexp, xq, gate, MmvqExtents::new(n_embd, n_ff, n), dispatch)?);
        out.push(plan_mmvq(&w.up_shexp, xq, up, MmvqExtents::new(n_embd, n_ff, n), dispatch)?);
        self.swiglu_down([gate, up, xq, shared], out)?;
        Ok((gscalar, shared))
    }

    /// SwiGLU of `gate` and `up` (into `gate`), then the down projection into `shared`.
    fn swiglu_down(&self, [gate, up, xq, shared]: [u64; 4], out: &mut Vec<Launch>) -> Result<()> {
        let (n, n_embd, n_ff) = (self.n, self.n_embd, self.n_ff);
        let count = n_ff * n;
        let args = vec![A::P(gate), A::P(up), A::P(gate), A::I32(count as i32)];
        out.push(Launch::new(
            &SHARED,
            E_NATIVE_SWIGLU,
            LaunchExtent::new([count.div_ceil(128) as u32, 1, 1], [128, 1, 1], 0),
            args,
        )?);
        out.push(plan_quantize_q8_1(gate, xq, n_ff, n)?);
        out.push(plan_mmvq(&self.w.down_shexp, xq, shared, MmvqExtents::new(n_ff, n_embd, n), self.knobs.dispatch)?);
        Ok(())
    }

    fn gate_scalar(&self, gscalar: u64, out: &mut Vec<Launch>) -> Result<()> {
        let (n, n_embd) = (self.n, self.n_embd);
        if self.knobs.native_bf16_extra && self.dec_batch && n > 1 {
            // one GEMV for all rows (outputs identical), one sigmoid launch with thread t = token t
            out.push(plan_bf16_gemv(
                StridedRows::new(self.xm, n_embd),
                self.w.gate_inp_shexp,
                StridedRows::new(gscalar, 1),
                Bf16GemvExtents::new(n_embd, 1, n),
            )?);
            if !self.tiny {
                out.push(Launch::new(
                    &SHARED,
                    E_SIGMOID_MULTI,
                    LaunchExtent::new([1, 1, 1], [n as u32, 1, 1], 0),
                    vec![A::P(gscalar)],
                )?);
            }
            return Ok(());
        }
        for t in 0..n {
            self.gate_scalar_row(self.tb + t, out)?;
        }
        Ok(())
    }

    fn gate_scalar_row(&self, row: usize, out: &mut Vec<Launch>) -> Result<()> {
        let n_embd = self.n_embd;
        let g_t = f32s(self.arena, "sh_g", row, 1)?;
        if self.knobs.native_bf16_extra {
            let x_t = f32s(self.arena, "mixed", row * n_embd, n_embd)?;
            out.push(plan_bf16_gemv(
                StridedRows::new(x_t, n_embd),
                self.w.gate_inp_shexp,
                StridedRows::new(g_t, 1),
                Bf16GemvExtents::new(n_embd, 1, 1),
            )?);
            if !self.tiny {
                out.push(Launch::new(&SHARED, E_SIGMOID, LaunchExtent::new([1, 1, 1], [1, 1, 1], 0), vec![A::P(g_t)])?);
            }
        } else {
            let args = vec![A::P(self.bf16(row, 1)?), A::P(self.w.gate_inp_shexp), A::P(g_t), A::I32(n_embd as i32)];
            out.push(Launch::new(&SHARED, E_SCALAR_GATE, LaunchExtent::new([1, 1, 1], [256, 1, 1], 0), args)?);
        }
        Ok(())
    }

    /// Scales the shared output rows by the gate scalar; `tiny` folds the sigmoid into the row scale (the gate buffer
    /// is left raw).
    fn scale_rows(&self, shared: u64, gscalar: u64, out: &mut Vec<Launch>) -> Result<()> {
        let grid = [self.n_embd.div_ceil(128) as u32, self.n as u32, 1];
        let args = vec![A::P(shared), A::P(gscalar), A::I32(self.n_embd as i32)];
        if self.tiny && self.knobs.native_bf16_extra {
            let (chain, entry) = (&super::super::chain::CHAIN, super::super::chain::E_SCALE_SIGMOID);
            out.push(Launch::new(chain, entry, LaunchExtent::new(grid, [128, 1, 1], 0), args)?);
        } else {
            out.push(Launch::new(&SHARED, E_SCALE_ROWS, LaunchExtent::new(grid, [128, 1, 1], 0), args)?);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// expert input quantization, grouped experts, hit add, combine
// ---------------------------------------------------------------------------------------------

/// `quantize_q8_1_rows(xm, n, N, nat_xq_ + tb * (N/32) * 36)`: `quantize_q8_1_kernel<<<ceil(n*N/256), 256>>>`.
/// Only the native (GGUF-format) experts; the S2 path (`quantize_q8_0_scaled` into hit_xq / hit_xs) is refused.
pub(crate) fn plan_quantize_expert_input(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    if !knobs.native_experts {
        return unavailable!(
            "quantize_expert_input",
            "S2 Q8_0 scaled experts (quantize_q8_0_scaled + moe_grouped_s2) have no window owner"
        );
    }
    let (n_embd, tb) = (g.n, rows.begin);
    let row_bytes = proj::q8_1_row_bytes(n_embd);
    let x = f32s(arena, "mixed", tb * n_embd, n * n_embd)?;
    let y = arena.span("nat_xq", tb * row_bytes, n * row_bytes)?;
    let total = n * n_embd;
    Ok(vec![Launch::new(
        &HEAD_IQ_EXPERT,
        E_QUANTIZE_Q8_1,
        LaunchExtent::new([total.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
        vec![A::P(x), A::P(y), A::I64(total as i64)],
    )?])
}

/// Byte offsets inside `hit_scratch_` (`native_expert_grouped`): gate, up, h (each `fa` bytes) then hq.
pub(crate) fn expert_scratch(cap: usize, n_ff: usize) -> (usize, usize) {
    let fa = align256(cap * n_ff * 4);
    let total = 3 * fa + align256(cap * (n_ff / 32) * 36);
    (fa, total)
}
