//! `LELEKA_SM120_HEAD_MIX_MULTI`: upstream's `STRATA_HEAD_MIX_MULTI` (verify.cpp 301-316 and 2327-2345, default on for
//! CUDA there). The final mixer of the window's tokens as ONE `fused_gr_read_multi` call (norm, down, up: three
//! launches for any window of up to the chunk limit of the card) instead of the five launches per token of
//! `plan_head_mix` (norm, down gemv, down-silu, up gemv, pre-final: 5 T launches).
//!
//! It is the layer read (`plan_hc_read`, the very same kernels and the very same variant and chunk decisions) over the
//! head's weights `output_hc_*`, without the pending write (`apply = false`: the last layer's write is
//! `plan_final_write`) and without an inject projection (`w_inject = 0`: the down kernels skip the inject block, the
//! up kernel never reads it). The multi kernels compute the sums of the native per-token `gr_read` in the same order
//! (the Original's `fused_gr_check` asserts it per card); the per-token rows `R`, `xn`, `lo`, `rs` are the arena slots
//! the per-token path used, and the mixed rows are the head rows' `mixed` buffer, so everything after (quantize, MMVQ,
//! argmax) is unchanged.

use super::plan_hc_read::hc_read_of_rows;
use super::{
    ArenaMap, Error, GrWindow, HC, HcAddrs, HeadAddrs, Launch, OriginalHcShape, Result, RowArgs, check_geometry,
    refuse,
};

/// The per-row addresses of head row `t`: no pending write (`bo_prev`, `inj_prev`), no inject output.
fn head_row(arena: &(impl ArenaMap + ?Sized), shape: OriginalHcShape, mixed_out_base: u64, t: usize) -> Result<RowArgs> {
    let (n, d, lr) = (shape.n(), shape.d(), shape.lr());
    Ok(RowArgs {
        r: arena.span("R", t * d * 4, d * 4)?,
        bo_prev: 0,
        inj_prev: 0,
        lo: arena.span("lo", t * lr * 4, lr * 4)?,
        rs: arena.span("rs", t * HC * 4, HC * 4)?,
        inject_out: 0,
        mixed: mixed_out_base + (t * n * 4) as u64,
    })
}

/// The launches of `fused_gr_read_multi` over the head weights for the window's first `rows` rows, writing row `t`'s
/// mixed vector at `mixed_out_base + t * n_embd * 4`. Refuses what `plan_head_mix` refuses (a non-native MMVF card).
pub(crate) fn plan_head_mix_multi(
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
    let per_row = (0..rows).map(|t| head_row(arena, cfg.shape, mixed_out_base, t)).collect::<Result<Vec<_>>>()?;
    let xn = arena.span("xn", 0, rows * cfg.shape.d() * 4)?;
    let hc = HcAddrs { norm: w.norm, down: w.down, up: w.up, inject: 0 };
    Ok(hc_read_of_rows(cfg, &hc, false, (&per_row, xn))?.launches())
}
