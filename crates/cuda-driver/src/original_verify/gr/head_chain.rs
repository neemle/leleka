//! `LELEKA_SM120_HEAD_CHAIN_BATCH` (design note `docs/experiments/verify-tail-and-gaps.md`): the graph tail after the
//! last layer, for all window rows at once. The literal tail launches, per row `t`, the residual write of the last
//! layer (`mtp_full_native_write`) and the five kernels of `lm_head_mix` (norm, down gemv, down-silu, up gemv,
//! pre-final): `6 T` dependent launches, each a latency-bound kernel of a few microseconds. With the switch:
//!
//! * the residual write of a group is ONE launch (`leleka_verify_final_write_rows`, grid.y = row);
//! * the head mix is FIVE launches whatever `T`: `leleka_verify_head_norm_rows`, the sealed multi-column
//!   `bf16_f32_mmvf_multi_kernel` (down), `mtp_full_down_silu` over the contiguous `lo` slots of the rows,
//!   `bf16_f32_mmvf_multi_kernel` (up), `leleka_verify_head_pre_final_rows`.
//!
//! Bitwise by construction, not by a tolerance: the three new kernels are the bodies of the kernels they batch with the
//! row as `blockIdx.y` (`sm120_head_chain.cu`), and the multi-column gemv runs the per-column fma chain and warp tree
//! of `mtp_full_mmvf256|160` (the same chain the multi-token projections of the layers already rely on). Nothing here
//! touches the arithmetic of the hyper-connection read of the head: `LELEKA_SM120_HEAD_MIX_MULTI` changed it (another
//! summation order, 25 of 2057 top-16 rows moved) and stays a separate, lossy-class switch; when both are on the
//! planner takes `plan_head_mix_multi` and only the residual write is batched. A window of one row keeps the literal
//! launches.
//!
//! The switch is resolved before capture (`resolve`, like `fused_down`) and carried in `GrConfig::head_chain_batch`;
//! the asset is sm_120 only (`Sm120Switches`: a card below 12.x never takes it) and loaded only when it is on.
use super::super::sm120::Sm120Switches;
use super::{
    A, ATTR_COMPUTE_CAPABILITY_MAJOR, ATTR_COMPUTE_CAPABILITY_MINOR, ArenaMap, AssetSpec, Bf16GemvExtents, D, EPS,
    GR_POST, GrConfig, HC, HeadAddrs, LR, Launch, LaunchExtent, N, OriginalVerifyGdnJournal, OriginalVerifyGeometry,
    QUARTER, Result, Rows, StridedRows, THREADS, plan_bf16_gemv,
};

pub(crate) const E_FINAL_WRITE_ROWS: &str = "leleka_verify_final_write_rows";
pub(crate) const E_HEAD_NORM_ROWS: &str = "leleka_verify_head_norm_rows";
pub(crate) const E_HEAD_PRE_FINAL_ROWS: &str = "leleka_verify_head_pre_final_rows";
/// Threads of the norm kernel (`mtp_full_gr_norm`); the element-wise kernels use `THREADS`.
const NORM_THREADS: u32 = 1024;

/// `sm120_head_chain.cu` (nvcc 13.2.86, `--fmad=true --use_fast_math`, the flags `mtp_original_full_gr_norm` and
/// `mtp_original_full_gr_post` were sealed with); plan entry in `scripts/gpu-bringup/extra-seal-plan.json` (group
/// `sm120-decode`).
pub(crate) static HEAD_CHAIN: AssetSpec = AssetSpec {
    name: "sm120_head_chain.ptx",
    ptx: concat!(include_str!("../../sm120_head_chain.ptx"), "\0").as_bytes(),
    sha: [
        108, 159, 128, 249, 97, 125, 144, 237, 99, 113, 100, 98, 16, 147, 170, 163, 30, 214, 120, 146, 251, 203, 3, 73,
        31, 110, 176, 118, 251, 64, 94, 168,
    ],
    entries: &[E_FINAL_WRITE_ROWS, E_HEAD_NORM_ROWS, E_HEAD_PRE_FINAL_ROWS],
    unsealed: "Original verifier asset unsealed: sm120_head_chain.ptx (HEAD_CHAIN_BATCH tail kernels)",
};

/// Resolves the switch for the card and the environment, before the assets are loaded. Said once per process.
pub(crate) fn resolve(journal: &OriginalVerifyGdnJournal<'_>, cfg: &GrConfig) -> Result<bool> {
    let major = journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = journal.window_device_attribute(ATTR_COMPUTE_CAPABILITY_MINOR)?;
    let on = Sm120Switches::from_env(major, minor).head_chain_batch && cfg.native_mmvf;
    if on {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("leleka-serve head chain batch: on (compute capability {major}.{minor})"));
    }
    Ok(on)
}

/// The asset the window preloads before capture (none when the switch is off).
pub(crate) fn assets(on: bool) -> Vec<&'static AssetSpec> {
    if on { vec![&HEAD_CHAIN] } else { Vec::new() }
}

impl GrConfig {
    /// This configuration with the switch resolved by `resolve`.
    pub(crate) fn with_head_chain_batch(self, on: bool) -> Self {
        Self { head_chain_batch: on, ..self }
    }
}

/// The residual write of the rows `rows` as one launch: `mtp_full_native_write` of every row in place, the row as
/// grid.y. The caller checked the rows and `cfg.native_mmvf`.
pub(super) fn final_write_rows(arena: &(impl ArenaMap + ?Sized), rows: Rows) -> Result<Launch> {
    let n = rows.len();
    let span = |name: &str, row_bytes: usize| arena.span(name, rows.begin * row_bytes, n * row_bytes);
    let (r, bo, inject) = (span("R", D * 4)?, span("bo", N * 4)?, span("inj2", HC * 4)?);
    let grid = [(D as u32).div_ceil(THREADS), n as u32, 1];
    let args = [A::P(r), A::P(bo), A::P(inject), A::I32(N as i32), A::I32(HC as i32), A::F32(QUARTER)];
    let strides = [A::I64(D as i64), A::I64(N as i64), A::I64(HC as i64)];
    Launch::new(
        &HEAD_CHAIN,
        E_FINAL_WRITE_ROWS,
        LaunchExtent::new(grid, [THREADS, 1, 1], 0),
        args.into_iter().chain(strides).collect(),
    )
}

/// The first addresses of the per-row buffers of the head mix and the row stride of `parts`, in floats.
struct HeadRows {
    r: u64,
    xn: u64,
    lo: u64,
    gated: u64,
    mixed: u64,
    gated_stride: usize,
}

impl HeadRows {
    /// The spans of the first `rows` rows of the window; `gated` is the first `D` floats of each `parts` slot.
    fn of(arena: &(impl ArenaMap + ?Sized), geo: &OriginalVerifyGeometry, mixed: u64, rows: usize) -> Result<Self> {
        let gated_stride = geo.k * N;
        Ok(Self {
            r: arena.span("R", 0, rows * D * 4)?,
            xn: arena.span("xn", 0, rows * D * 4)?,
            lo: arena.span("lo", 0, rows * LR * 4)?,
            gated: arena.span("parts", 0, ((rows - 1) * gated_stride + D) * 4)?,
            mixed,
            gated_stride,
        })
    }
}

/// The five launches of the head mix over the first `rows >= 2` rows of the window, writing the mixed vector of row
/// `t` at `mixed_base + t * N * 4`. The caller checked the rows, the geometry and `cfg.native_mmvf`.
pub(super) fn head_mix_rows(
    arena: &(impl ArenaMap + ?Sized),
    geo: &OriginalVerifyGeometry,
    w: &HeadAddrs,
    (mixed_base, rows): (u64, usize),
) -> Result<Vec<Launch>> {
    let h = HeadRows::of(arena, geo, mixed_base, rows)?;
    let (x_rows, lo_rows) = (StridedRows::new(h.xn, D), StridedRows::new(h.lo, LR));
    let down = plan_bf16_gemv(x_rows, w.down, lo_rows, Bf16GemvExtents::new(D, LR, rows))?;
    let gated_rows = StridedRows::new(h.gated, h.gated_stride);
    let up = plan_bf16_gemv(lo_rows, w.up, gated_rows, Bf16GemvExtents::new(LR, D, rows))?;
    Ok(vec![norm_rows(&h, w.norm, rows)?, down, down_silu_rows(&h, rows)?, up, pre_final_rows(&h, rows)?])
}

/// `mtp_full_gr_norm` of every row as one launch: grid (hc, rows), the weight rows shared by the rows.
fn norm_rows(h: &HeadRows, weight: u64, rows: usize) -> Result<Launch> {
    let args = [A::P(h.r), A::P(weight), A::P(h.xn), A::I32(N as i32), A::F32(EPS), A::I64(D as i64), A::I64(D as i64)];
    let extent = LaunchExtent::new([HC as u32, rows as u32, 1], [NORM_THREADS, 1, 1], 0);
    Launch::new(&HEAD_CHAIN, E_HEAD_NORM_ROWS, extent, args.to_vec())
}

/// `mtp_full_down_silu` over the `rows * LR` contiguous floats of the `lo` slots of the rows: element-wise, so one
/// launch of the sealed kernel computes every element as its own launch did.
fn down_silu_rows(h: &HeadRows, rows: usize) -> Result<Launch> {
    let count = rows * LR;
    let extent = LaunchExtent::new([(count as u32).div_ceil(THREADS), 1, 1], [THREADS, 1, 1], 0);
    Launch::new(&GR_POST, "mtp_full_down_silu", extent, vec![A::P(h.lo), A::I32(count as i32), A::F32(QUARTER)])
}

/// `mtp_full_pre_final` of every row as one launch.
fn pre_final_rows(h: &HeadRows, rows: usize) -> Result<Launch> {
    let args = [A::P(h.xn), A::P(h.gated), A::P(h.mixed), A::I32(N as i32), A::I32(HC as i32), A::F32(QUARTER)];
    let strides = [A::I64(D as i64), A::I64(h.gated_stride as i64), A::I64(N as i64)];
    let extent = LaunchExtent::new([(N as u32).div_ceil(THREADS), rows as u32, 1], [THREADS, 1, 1], 0);
    Launch::new(&HEAD_CHAIN, E_HEAD_PRE_FINAL_ROWS, extent, args.into_iter().chain(strides).collect())
}
