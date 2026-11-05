//! Moved out of the parent module by STRA-338: fn plan_f32_to_bf16, fn plan_route, fn plan_router, fn plan_shared_expert, fn plan_quantize_expert_input, fn expert_scratch.

#[allow(unused_imports)]
use super::*;


/// `f32_to_bf16_bulk(x, y, count)`: `to_bf16_kernel<<<ceil(count/256), 256>>>(x, y, count)`.
pub(super) fn plan_f32_to_bf16(x: u64, y: u64, count: usize) -> Result<Launch> {
    Launch::new(
        &ELEMENT,
        E_TO_BF16,
        [count.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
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
        [tokens as u32, 1, 1],
        [32, 8, 1],
        0,
        vec![A::P(logits), A::P(ids), A::P(weights)],
    )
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
    rows: Rows,
    batched: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, ne, k, tb) = (g.n, g.experts, g.k, rows.begin);
    if ne != 512 || k != 10 {
        return unavailable!("router", "the router kernels are the canonical 512 experts x top-10 only");
    }
    let mixed = |t: usize, c: usize| f32s(arena, "mixed", t * n_embd, c * n_embd);
    let logits = |t: usize, c: usize| f32s(arena, "logits", t * ne, c * ne);
    let ids = |t: usize, c: usize| items(arena, "ids", t * k, c * k, 4);
    let weights = |t: usize, c: usize| f32s(arena, "w", t * k, c * k);
    if batched {
        if n < 2 || !knobs.native_router {
            return Err(Error::InvalidQwenShape);
        }
        let (x, y) = (mixed(tb, n)?, logits(tb, n)?);
        return Ok(vec![
            plan_bf16_gemv(x, n_embd, router, y, ne, n_embd, ne, n)?,
            plan_route(y, ids(tb, n)?, weights(tb, n)?, n)?,
        ]);
    }
    if !knobs.native_bf16 {
        return unavailable!(
            "router",
            "per-row routing without --native-bf16 needs f32_to_bf16_bulk + bf16_gemv_split, which has no sealed owner"
        );
    }
    let mut out = Vec::with_capacity(2 * n);
    for t in rows.begin..rows.end {
        let (x, y) = (mixed(t, 1)?, logits(t, 1)?);
        out.push(plan_bf16_gemv(x, n_embd, router, y, ne, n_embd, ne, 1)?);
        if knobs.native_router {
            out.push(plan_route(y, ids(t, 1)?, weights(t, 1)?, 1)?);
        } else {
            // router_top10(logits, 1, NE, K, ids, weights): threads = min(NE, 512) rounded to a warp,
            // smem = taken (NE rounded to 16) + NE doubles + NE floats.
            let smem = ((ne + 15) & !15) + ne * 8 + ne * 4;
            out.push(Launch::new(
                &ROUTER_LEGACY,
                E_ROUTER_TOP10,
                [1, 1, 1],
                [((ne.min(512) + 31) & !31) as u32, 1, 1],
                smem as u32,
                vec![A::P(y), A::I32(1), A::I32(ne as i32), A::I32(k as i32), A::P(ids(t, 1)?), A::P(weights(t, 1)?)],
            )?);
        }
    }
    Ok(out)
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
    rows: Rows,
    dec_batch: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
    let xm = f32s(arena, "mixed", tb * n_embd, n * n_embd)?;
    let bf16 = |t: usize, c: usize| items(arena, "sh_bf16", t * n_embd, c * n_embd, 2);
    let mut out = Vec::new();
    let tiny = super::super::chain::flags().tiny;
    // `sh_bf16` is read only by the scalar gate that runs without --native-bf16-extra
    if tiny && knobs.native_bf16_extra {
    } else if dec_batch {
        out.push(plan_f32_to_bf16(xm, bf16(tb, n)?, n * n_embd)?);
    } else {
        for t in rows.begin..rows.end {
            out.push(plan_f32_to_bf16(f32s(arena, "mixed", t * n_embd, n_embd)?, bf16(t, 1)?, n_embd)?);
        }
    }
    // shared_expert_multi
    // `nw.q8_1 = xq_`: first the n activation rows (N values), then the n activated gate rows (n_ff values)
    let xq = arena.span("xq", 0, n * proj::q8_1_row_bytes(n_embd.max(n_ff)))?;
    let gate = f32s(arena, "sh_gate", tb * n_ff, n * n_ff)?;
    let up = f32s(arena, "sh_up", tb * n_ff, n * n_ff)?;
    let gscalar = f32s(arena, "sh_g", tb, n)?;
    let shared = f32s(arena, "shared", tb * n_embd, n * n_embd)?;
    out.push(plan_quantize_q8_1(xm, xq, n_embd, n)?);
    out.push(plan_mmvq(&w.gate_shexp, xq, gate, n_embd, n_ff, n, knobs.dispatch)?);
    out.push(plan_mmvq(&w.up_shexp, xq, up, n_embd, n_ff, n, knobs.dispatch)?);
    let count = n_ff * n;
    out.push(Launch::new(
        &SHARED,
        E_NATIVE_SWIGLU,
        [count.div_ceil(128) as u32, 1, 1],
        [128, 1, 1],
        0,
        vec![A::P(gate), A::P(up), A::P(gate), A::I32(count as i32)],
    )?);
    out.push(plan_quantize_q8_1(gate, xq, n_ff, n)?);
    out.push(plan_mmvq(&w.down_shexp, xq, shared, n_ff, n_embd, n, knobs.dispatch)?);
    if knobs.native_bf16_extra && dec_batch && n > 1 {
        // one GEMV for all rows (outputs identical), one sigmoid launch with thread t = token t
        out.push(plan_bf16_gemv(xm, n_embd, w.gate_inp_shexp, gscalar, 1, n_embd, 1, n)?);
        if !tiny {
            out.push(Launch::new(&SHARED, E_SIGMOID_MULTI, [1, 1, 1], [n as u32, 1, 1], 0, vec![A::P(gscalar)])?);
        }
    } else {
        for t in 0..n {
            let g_t = f32s(arena, "sh_g", tb + t, 1)?;
            if knobs.native_bf16_extra {
                let x_t = f32s(arena, "mixed", (tb + t) * n_embd, n_embd)?;
                out.push(plan_bf16_gemv(x_t, n_embd, w.gate_inp_shexp, g_t, 1, n_embd, 1, 1)?);
                if !tiny {
                    out.push(Launch::new(&SHARED, E_SIGMOID, [1, 1, 1], [1, 1, 1], 0, vec![A::P(g_t)])?);
                }
            } else {
                out.push(Launch::new(
                    &SHARED,
                    E_SCALAR_GATE,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    vec![A::P(bf16(tb + t, 1)?), A::P(w.gate_inp_shexp), A::P(g_t), A::I32(n_embd as i32)],
                )?);
            }
        }
    }
    if tiny && knobs.native_bf16_extra {
        // sigmoid of the gate scalar folded into the row scale (the gate buffer is left raw)
        out.push(Launch::new(
            &super::super::chain::CHAIN,
            super::super::chain::E_SCALE_SIGMOID,
            [n_embd.div_ceil(128) as u32, n as u32, 1],
            [128, 1, 1],
            0,
            vec![A::P(shared), A::P(gscalar), A::I32(n_embd as i32)],
        )?);
        return Ok(out);
    }
    out.push(Launch::new(
        &SHARED,
        E_SCALE_ROWS,
        [n_embd.div_ceil(128) as u32, n as u32, 1],
        [128, 1, 1],
        0,
        vec![A::P(shared), A::P(gscalar), A::I32(n_embd as i32)],
    )?);
    Ok(out)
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
        [total.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        vec![A::P(x), A::P(y), A::I64(total as i64)],
    )?])
}

/// Byte offsets inside `hit_scratch_` (`native_expert_grouped`): gate, up, h (each `fa` bytes) then hq.
pub(crate) fn expert_scratch(cap: usize, n_ff: usize) -> (usize, usize) {
    let fa = align256(cap * n_ff * 4);
    let total = 3 * fa + align256(cap * (n_ff / 32) * 36);
    (fa, total)
}
