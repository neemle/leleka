//! Moved out of the parent module by STRA-338: fn plan_expert_groups, fn plan_hit_add, fn plan_combine.

#[allow(unused_imports)]
use super::*;

/// `grouped(gp, gs, gn)` of `post`: `native_expert_grouped(L, ...)` for one tier, `L` the layer's native
/// layout and `cap = n * K` groups / entries.
pub(crate) fn plan_expert_groups(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    formats: &OriginalVerifyExpertFormats,
    layer: usize,
    rows: Rows,
    tier: ExpertTier,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    if !knobs.native_experts {
        return unavailable!(
            "expert_groups",
            "S2 Q8_0 scaled experts (moe_grouped_s2) have no window owner; only native experts are bound"
        );
    }
    let blob = formats.blob(layer)?;
    if blob.n_embd != g.n || blob.n_ff != g.ff {
        return Err(Error::InvalidQwenShape);
    }
    let gu_entry = GU_ENTRIES.iter().find(|e| e.0 == blob.gu_type).ok_or(Error::UnsupportedQwenOperation)?.1;
    let down_entry = DOWN_ENTRIES.iter().find(|e| e.0 == blob.d_type).ok_or(Error::UnsupportedQwenOperation)?.1;
    let layout = PlanLayout::new(g.max_t * g.k);
    let (ptr_word, start_word, count_word) = match tier {
        ExpertTier::Vram => (layout.ptr, layout.start, layout.counts),
        ExpertTier::Pcie => (layout.ptr2, layout.start2, layout.counts + 2),
    };
    let group = rows.group;
    let grp_ptr = plan_word(arena, g, group, ptr_word)?;
    let grp_start = plan_word(arena, g, group, start_word)?;
    let n_groups = plan_word(arena, g, group, count_word)?;
    let ent_dst = plan_word(arena, g, group, layout.dst)?;
    let ent_tok = plan_word(arena, g, group, layout.tok)?;
    let (n_embd, n_ff, tb) = (g.n, g.ff, rows.begin);
    let cap = n * g.k;
    let row_bytes = proj::q8_1_row_bytes(n_embd);
    let x_q8_1 = arena.span("nat_xq", tb * row_bytes, n * row_bytes)?;
    let (fa, scratch_bytes) = expert_scratch(cap, n_ff);
    let scratch = arena.span("hit_scratch", 0, scratch_bytes)?;
    let (gate, up, h, hq) = (scratch, scratch + fa as u64, scratch + 2 * fa as u64, scratch + 3 * fa as u64);
    let out = f32s(arena, "hit_out", tb * g.k * n_embd, cap * n_embd)?;
    let nh = cap * n_ff;
    let words = blob.words();
    let tiny = super::super::chain::flags().tiny;
    let swiglu_quant = |tiny: bool| -> Result<Vec<Launch>> {
        if tiny {
            return Ok(vec![Launch::new(
                &super::super::chain::CHAIN,
                super::super::chain::E_SWIGLU_QUANT,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(gate), A::P(up), A::P(h), A::P(hq), A::I64(nh as i64)],
            )?]);
        }
        Ok(vec![
            Launch::new(
                &HEAD_IQ_EXPERT,
                E_SWIGLU_ENTRIES,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(gate), A::P(up), A::P(h), A::I64(nh as i64)],
            )?,
            Launch::new(
                &HEAD_IQ_EXPERT,
                E_QUANTIZE_Q8_1,
                [nh.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                vec![A::P(h), A::P(hq), A::I64(nh as i64)],
            )?,
        ])
    };
    let mut launches = Vec::with_capacity(4);
    // sm_120 GU_SWIGLU: one launch for gate/up + SwiGLU + q8_1 where the layer's format has the fused kernel (80 dots a row at n_embd 2560, n_ff a multiple of 32)
    let fused = if knobs.gu_swiglu && blob.n_embd == 2560 && blob.n_ff % 32 == 0 {
        super::super::sm120::gu_swiglu_entry(blob.gu_type)
    } else {
        None
    };
    if let Some(entry) = fused {
        // upstream's 88-byte NativeExpertLayout: the 64 bytes above, then tail_off, had_block (+ padding) and d_signs, all zero
        let mut fused_words = words.clone();
        fused_words.extend([0u64; 3]);
        launches.push(Launch::new(
            &super::super::sm120::GU_SWIGLU,
            entry,
            [(n_ff / 32) as u32, cap as u32, 1],
            [512, 1, 1],
            0,
            vec![
                A::P(grp_ptr),
                A::P(grp_start),
                A::P(n_groups),
                A::P(ent_tok),
                A::P(x_q8_1),
                A::Words(fused_words),
                A::P(hq),
            ],
        )?);
    } else {
        launches.push(Launch::new(
            &EXPERTS,
            gu_entry,
            [(2 * n_ff).div_ceil(8) as u32, cap as u32, 1],
            [256, 1, 1],
            0,
            vec![
                A::P(grp_ptr),
                A::P(grp_start),
                A::P(n_groups),
                A::P(ent_tok),
                A::P(x_q8_1),
                A::Words(words.clone()),
                A::P(gate),
                A::P(up),
            ],
        )?);
        launches.extend(swiglu_quant(tiny)?);
    }
    launches.push(Launch::new(
        &EXPERTS,
        down_entry,
        [n_embd.div_ceil(8) as u32, cap as u32, 1],
        [256, 1, 1],
        0,
        vec![A::P(grp_ptr), A::P(grp_start), A::P(n_groups), A::P(ent_dst), A::P(hq), A::Words(words), A::P(out)],
    )?);
    Ok(launches)
}

/// `moe_hit_add(parts_ + tb*K*N, hit_out, p_dst, p_counts + 1, cap, N)`:
/// `add_hits_kernel<<<(min(ceil(N/256), 8), cap), 256>>>`.
pub(crate) fn plan_hit_add(arena: &dyn ArenaMap, g: &OriginalVerifyGeometry, rows: Rows) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let layout = PlanLayout::new(g.max_t * g.k);
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    let cap = n * k;
    let parts = f32s(arena, "parts", tb * k * n_embd, cap * n_embd)?;
    let hit_out = f32s(arena, "hit_out", tb * k * n_embd, cap * n_embd)?;
    let dst = plan_word(arena, g, rows.group, layout.dst)?;
    let count = plan_word(arena, g, rows.group, layout.counts + 1)?;
    Ok(vec![Launch::new(
        &S2_HITS,
        E_ADD_HITS,
        [n_embd.div_ceil(256).min(8) as u32, cap as u32, 1],
        [256, 1, 1],
        0,
        vec![A::P(parts), A::P(hit_out), A::P(dst), A::P(count), A::I32(n_embd as i32)],
    )?])
}

/// The MoE combine of a group. `batched` is the recorder's `dec_batch && n > 1 && native_combine`: ONE
/// `native_moe_combine_multi` launch (`grid.y` = token). Otherwise `moe_combine_parts` per row:
/// `native_moe_combine` (same kernel, one token) or the legacy double-precision `moe_combine`.
pub(crate) fn plan_combine(
    arena: &dyn ArenaMap,
    g: &OriginalVerifyGeometry,
    knobs: &MoeKnobs,
    rows: Rows,
    batched: bool,
) -> Result<Vec<Launch>> {
    let n = check_rows(g, rows)?;
    let (n_embd, k, tb) = (g.n, g.k, rows.begin);
    let native = |parts: u64, w: u64, shared: u64, bo: u64, tokens: usize| {
        Launch::new(
            &COMBINE,
            E_COMBINE,
            [n_embd.div_ceil(256) as u32, tokens as u32, 1],
            [256, 1, 1],
            0,
            vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I64(n_embd as i64), A::I32(k as i32)],
        )
    };
    if batched {
        if n < 2 || !knobs.native_combine {
            return Err(Error::InvalidQwenShape);
        }
        return Ok(vec![native(
            f32s(arena, "parts", tb * k * n_embd, n * k * n_embd)?,
            f32s(arena, "w", tb * k, n * k)?,
            f32s(arena, "shared", tb * n_embd, n * n_embd)?,
            f32s(arena, "bo", tb * n_embd, n * n_embd)?,
            n,
        )?]);
    }
    let mut out = Vec::with_capacity(n);
    for t in rows.begin..rows.end {
        let parts = f32s(arena, "parts", t * k * n_embd, k * n_embd)?;
        let w = f32s(arena, "w", t * k, k)?;
        let shared = f32s(arena, "shared", t * n_embd, n_embd)?;
        let bo = f32s(arena, "bo", t * n_embd, n_embd)?;
        if knobs.native_combine {
            out.push(native(parts, w, shared, bo, 1)?);
        } else {
            out.push(Launch::new(
                &SHARED,
                E_MOE_COMBINE,
                [n_embd.div_ceil(128) as u32, 1, 1],
                [128, 1, 1],
                0,
                vec![A::P(parts), A::P(w), A::P(shared), A::P(bo), A::I32(n_embd as i32), A::I32(k as i32), A::I32(1)],
            )?);
        }
    }
    Ok(out)
}
