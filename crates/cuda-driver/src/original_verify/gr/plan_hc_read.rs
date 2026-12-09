//! Planner of the GR read launches (norm, down, up) per window half, the final residual write of the last layer
//! and the per-token head mix. Picks tiled, buffered or fused down kernels by card limits.

use super::{
    A, ArenaMap, Bf16GemvExtents, E_NORM, E_SPLIT, E_UP, EPS, Error, GR_FUSED, GR_NORM, GR_POST, GrConfig, GrVariant,
    GrWindow, HC, HcAddrs, HcHalf, HcReadPlan, HeadAddrs, Launch, LaunchExtent, OriginalHcShape,
    OriginalVerifyGeometry, QUARTER, Result, RowArgs, Rows, StridedRows, THREADS, check_geometry, check_rows,
    chunk_words, multi_words, plan_bf16_gemv, refuse, row_span, tiled_down_geometry,
};

/// `gr_read_group(half, apply, inj_prev, inj_out)` of `pre(l, group)` for the window rows
/// `[tb, te)`: `fused_gr_read_multi(fa, n, xn_ + tb * hc * n_embd, ...)`.
///
/// Per row `t`: `R = R_out = R_ + t*HC*N` (in place), `bo_prev = bo_ + t*N`, `lo = lo_ + t*hc_lr`,
/// `rs = rs_ + t*HC`, `mixed = mixed_ + t*N`; the attention half reads `inj2_` and writes `inj_`, the
/// FFN half the reverse.
pub(crate) fn plan_hc_read(
    window: GrWindow<'_>,
    w: &HcAddrs,
    half: HcHalf,
    apply: bool,
    rows: Rows,
) -> Result<HcReadPlan> {
    let GrWindow { arena, geo, cfg } = window;
    check_rows(geo, rows)?;
    let per_row = hc_read_rows(arena, cfg.shape, half, rows)?;
    let d = cfg.shape.d();
    let xn = arena.span("xn", rows.begin * d * 4, rows.len() * d * 4)?;
    hc_read_of_rows(cfg, w, apply, (&per_row, xn))
}

/// The three kernel groups of one `fused_gr_read_multi` call over `(per-row addresses, the xn staging span)`; shared by
/// the layer reads and the head mix of `LELEKA_SM120_HEAD_MIX_MULTI`.
pub(super) fn hc_read_of_rows(
    cfg: &GrConfig,
    w: &HcAddrs,
    apply: bool,
    (per_row, xn): (&[RowArgs], u64),
) -> Result<HcReadPlan> {
    let n = per_row.len();
    let full = multi_words(per_row, w, apply, xn);
    let chain_gr = super::super::chain::flags().gr && cfg.variant == GrVariant::Staged;
    let norm = hc_read_norm(cfg, chain_gr, n, &full)?;
    let down = hc_read_down(cfg, chain_gr, n, &full)?;
    let up = hc_read_up(cfg.shape, chain_gr, full)?;
    Ok(HcReadPlan { norm, down, up })
}

/// The per-row argument spans of the window rows; the attention half reads `inj2` and writes `inj`, the FFN the
/// reverse.
pub(super) fn hc_read_rows(
    arena: &(impl ArenaMap + ?Sized),
    shape: OriginalHcShape,
    half: HcHalf,
    rows: Rows,
) -> Result<Vec<RowArgs>> {
    let (inj_prev_name, inj_out_name) = match half {
        HcHalf::Attention => ("inj2", "inj"),
        HcHalf::Ffn => ("inj", "inj2"),
    };
    let mut per_row = Vec::with_capacity(rows.len());
    for t in rows.begin..rows.end {
        per_row.push(RowArgs {
            r: row_span(arena, "R", t, shape.d() * 4)?,
            bo_prev: row_span(arena, "bo", t, shape.n() * 4)?,
            inj_prev: row_span(arena, inj_prev_name, t, HC * 4)?,
            lo: row_span(arena, "lo", t, shape.lr() * 4)?,
            rs: row_span(arena, "rs", t, HC * 4)?,
            inject_out: row_span(arena, inj_out_name, t, HC * 4)?,
            mixed: row_span(arena, "mixed", t, shape.n() * 4)?,
        });
    }
    Ok(per_row)
}

/// norm: variant >= split is [n, 4] blocks, the plain read [n] blocks
fn hc_read_norm(cfg: &GrConfig, chain_gr: bool, n: usize, full: &[u64]) -> Result<Launch> {
    if chain_gr {
        Launch::new(
            &super::super::chain::CHAIN,
            super::super::chain::E_GR_SPLIT,
            LaunchExtent::new([n as u32, HC as u32, 1], [THREADS, 1, 1], 0),
            vec![A::Words(full.to_vec())],
        )
    } else if cfg.variant == GrVariant::Plain {
        Launch::new(
            &GR_FUSED,
            E_NORM,
            LaunchExtent::new([n as u32, 1, 1], [THREADS, 1, 1], 0),
            vec![A::Words(full.to_vec())],
        )
    } else {
        Launch::new(
            &GR_FUSED,
            E_SPLIT,
            LaunchExtent::new([n as u32, HC as u32, 1], [THREADS, 1, 1], 0),
            vec![A::Words(full.to_vec())],
        )
    }
}

/// down: launches of as many tokens as the shared memory allows
fn hc_read_down(cfg: &GrConfig, chain_gr: bool, n: usize, full: &[u64]) -> Result<Vec<Launch>> {
    let staged = cfg.variant == GrVariant::Staged;
    let per_token = if staged { 2 * cfg.shape.staged_tile() * 4 } else { cfg.tile * 4 };
    let chunk_tok = if staged { cfg.chunk_staged } else { cfg.chunk_plain };
    if chunk_tok == 0 {
        return Err(Error::InvalidQwenShape);
    }
    let mut down = Vec::new();
    let mut c0 = 0;
    while c0 < n {
        let ct = (n - c0).min(chunk_tok);
        let shared = ct as u32 * per_token;
        if shared > cfg.usable_shared {
            // the card cannot launch it (Original would fail the launch)
            return Err(Error::InvalidProjectionShape);
        }
        let words = || chunk_words(cfg.shape, full, (c0, ct));
        down.push(hc_read_down_chunk(cfg, chain_gr && staged, (ct, shared), words)?);
        c0 += ct;
    }
    Ok(down)
}

/// One down launch of `ct` tokens: the tiled or two/three-buffer chain kernel under `chain_staged`, else the fused one.
fn hc_read_down_chunk(
    cfg: &GrConfig,
    chain_staged: bool,
    (ct, shared): (usize, u32),
    words: impl FnOnce() -> Vec<u64>,
) -> Result<Launch> {
    if chain_staged && super::super::chain::down_tiled() {
        return hc_read_down_tiled(cfg, ct, words);
    }
    if chain_staged {
        return hc_read_down_buffered(cfg, ct, words);
    }
    let extent = LaunchExtent::new([cfg.shape.down_blocks(), 1, 1], [THREADS, 1, 1], shared);
    Launch::new(&GR_FUSED, cfg.down_entry(), extent, vec![A::Words(words())])
}

/// The tiled chain down kernel. Same arithmetic as the staged kernel; blocks of 8 rows x 2 tokens (grid.y = ceil(ct /
/// 2)) spread the work over the SMs, the whole weight row in registers, four tile buffers of two tokens in flight.
fn hc_read_down_tiled(cfg: &GrConfig, ct: usize, words: impl FnOnce() -> Vec<u64>) -> Result<Launch> {
    use super::super::chain;
    let (grid, shared) = tiled_down_geometry(cfg.shape, ct);
    if shared > cfg.usable_shared {
        return Err(Error::InvalidProjectionShape);
    }
    let entry = chain::E_GR_DOWN_T2W8;
    Launch::new(&chain::CHAIN, entry, LaunchExtent::new(grid, [THREADS, 1, 1], shared), vec![A::Words(words())])
}

/// The two/three-buffer chain down kernel. Same arithmetic as the staged kernel; the whole weight row in registers and
/// three (two above six tokens) tile buffers in flight.
fn hc_read_down_buffered(cfg: &GrConfig, ct: usize, words: impl FnOnce() -> Vec<u64>) -> Result<Launch> {
    use super::super::chain;
    let (entry, buffers) = if ct <= 6 { (chain::E_GR_DOWN_NB3, 3) } else { (chain::E_GR_DOWN_NB2, 2) };
    let shared = buffers * ct as u32 * (cfg.shape.staged_tile() * 4);
    if shared > cfg.usable_shared {
        return Err(Error::InvalidProjectionShape);
    }
    let blocks = [cfg.shape.down_blocks(), 1, 1];
    Launch::new(&chain::CHAIN, entry, LaunchExtent::new(blocks, [THREADS, 1, 1], shared), vec![A::Words(words())])
}

pub(super) fn hc_read_up(shape: OriginalHcShape, chain_gr: bool, full: Vec<u64>) -> Result<Launch> {
    if chain_gr {
        // 16 columns per block with every load of the block's rows hoisted; chain_gr_up8 (twice the blocks) is the
        // alternative shape
        let (entry, blocks) = if super::super::chain::up8() {
            (super::super::chain::E_GR_UP8, shape.up_blocks() * 2)
        } else {
            (super::super::chain::E_GR_UP16, shape.up_blocks())
        };
        Launch::new(
            &super::super::chain::CHAIN,
            entry,
            LaunchExtent::new([blocks, 1, 1], [THREADS, 1, 1], 0),
            vec![A::Words(full)],
        )
    } else {
        let extent = LaunchExtent::new([shape.up_blocks(), 1, 1], [THREADS, 1, 1], 0);
        Launch::new(&GR_FUSED, E_UP, extent, vec![A::Words(full)])
    }
}

// ------------------------------------------------------------------------------------------------
// gr_write: the last layer's final residual write, and the PLE pending write
// ------------------------------------------------------------------------------------------------

/// `gr_write(Rt(t), bo_ + t*N, inj2_ + t*HC, gs, Rt(t), cs)` for one window row: `native_gr_post`.
pub(super) fn write_row(
    arena: &(impl ArenaMap + ?Sized),
    cfg: &GrConfig,
    row: usize,
    producer: &'static str,
) -> Result<Launch> {
    if !cfg.native_mmvf {
        return Err(refuse(producer));
    }
    let (n, d) = (cfg.shape.n(), cfg.shape.d());
    let r = row_span(arena, "R", row, d * 4)?;
    let bo = row_span(arena, "bo", row, n * 4)?;
    let inject = row_span(arena, "inj2", row, HC * 4)?;
    Launch::new(
        &GR_POST,
        "mtp_full_native_write",
        LaunchExtent::new([(d as u32).div_ceil(THREADS), 1, 1], [THREADS, 1, 1], 0),
        vec![A::P(r), A::P(bo), A::P(inject), A::P(r), A::I32(n as i32), A::I32(HC as i32), A::F32(QUARTER)],
    )
}

/// `for t in [tb, te): gr_write(Rt(t), bo_+t*N, inj2_+t*HC, gs, Rt(t), cs)` of the last layer.
pub(crate) fn plan_final_write(
    arena: &(impl ArenaMap + ?Sized),
    geo: &OriginalVerifyGeometry,
    cfg: &GrConfig,
    rows: Rows,
) -> Result<Vec<Launch>> {
    check_rows(geo, rows)?;
    if cfg.head_chain_batch && rows.len() > 1 && cfg.native_mmvf {
        return Ok(vec![super::head_chain::final_write_rows(arena, cfg.shape, rows)?]);
    }
    (rows.begin..rows.end).map(|t| write_row(arena, cfg, t, "final_write")).collect()
}

// ------------------------------------------------------------------------------------------------
// head: lm_head_mix per token
// ------------------------------------------------------------------------------------------------

/// The per-token `lm_head_mix(wt, g, bb, cs, err)` of the head section: the native
/// `gr_read(R, output_hc_norm, output_hc_down, output_hc_up, nullptr, ...)` writing the mixed row
/// `t` at `mixed_out_base + t*N*4` (the head rows' `mixed`, which the `head_->loaded()` path
/// quantizes and projects next).
///
/// Per row, in order: `native_gr_rms_norm_weighted(R_t -> xn)`, `bf16_gemv_fp32_mmvf(xn, down -> lo)`,
/// `native_gr_down_silu(lo)`, `bf16_gemv_fp32_mmvf(lo, up -> gated)`, `native_gr_pre_gated<false>(xn,
/// gated -> mixed)` (no injection: the final mixer). The Original's per-session `bb.gr` workspace
/// (xn, gated, lo) is carved from arena spans that are dead after the layers: `xn` slot `t`, `lo`
/// slot `t` and the first `HC*N` floats of `parts` slot `t`.
pub(crate) fn plan_head_mix(
    window: GrWindow<'_>,
    w: &HeadAddrs,
    mixed_out_base: u64,
    rows: usize,
) -> Result<Vec<Launch>> {
    let GrWindow { arena, geo, cfg } = window;
    check_geometry(geo)?;
    if !(1..=geo.max_t).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    if !cfg.native_mmvf {
        return Err(refuse("head"));
    }
    if cfg.head_chain_batch && rows > 1 {
        return super::head_chain::head_mix_rows(arena, geo, w, (mixed_out_base, rows));
    }
    let mut out = Vec::with_capacity(rows * 5);
    for t in 0..rows {
        out.extend(head_mix_row(arena, geo, w, mixed_out_base, t)?);
    }
    Ok(out)
}

/// The five launches of one head row `t`: norm, down gemv, down-silu, up gemv, final pre-mix.
fn head_mix_row(
    arena: &(impl ArenaMap + ?Sized),
    geo: &OriginalVerifyGeometry,
    w: &HeadAddrs,
    mixed_base: u64,
    t: usize,
) -> Result<[Launch; 5]> {
    let shape = OriginalHcShape::compiled(geo.n, geo.hc, geo.lr)?;
    let (n, d, lr) = (shape.n(), shape.d(), shape.lr());
    let r = row_span(arena, "R", t, d * 4)?;
    let xn = row_span(arena, "xn", t, d * 4)?;
    let lo = row_span(arena, "lo", t, lr * 4)?;
    let gated = arena.span("parts", t * geo.k * n * 4, d * 4)?;
    let mixed = mixed_base + (t * n * 4) as u64;
    // native_gr_rms_norm_weighted(R, w_norm, xn, n_embd, hc, eps): n_cols >= 1024 -> <1024>, hc blocks
    let norm_args = vec![A::P(r), A::P(w.norm), A::P(xn), A::I32(n as i32), A::F32(EPS)];
    let norm =
        Launch::new(&GR_NORM, "mtp_full_gr_norm", LaunchExtent::new([HC as u32, 1, 1], [1024, 1, 1], 0), norm_args)?;
    let down =
        plan_bf16_gemv(StridedRows::new(xn, d), w.down, StridedRows::new(lo, lr), Bf16GemvExtents::new(d, lr, 1))?;
    let silu_grid = [(lr as u32).div_ceil(THREADS), 1, 1];
    let silu_args = vec![A::P(lo), A::I32(lr as i32), A::F32(QUARTER)];
    let silu =
        Launch::new(&GR_POST, "mtp_full_down_silu", LaunchExtent::new(silu_grid, [THREADS, 1, 1], 0), silu_args)?;
    let up =
        plan_bf16_gemv(StridedRows::new(lo, lr), w.up, StridedRows::new(gated, d), Bf16GemvExtents::new(lr, d, 1))?;
    let pre_grid = [(n as u32).div_ceil(THREADS), 1, 1];
    let pre_args = vec![A::P(xn), A::P(gated), A::P(mixed), A::I32(n as i32), A::I32(HC as i32), A::F32(QUARTER)];
    let pre = Launch::new(&GR_POST, "mtp_full_pre_final", LaunchExtent::new(pre_grid, [THREADS, 1, 1], 0), pre_args)?;
    Ok([norm, down, silu, up, pre])
}
