//! verify-qsa-fused-prelude: the K/V and indexer appends of a QSA layer of the verify window as two launches
//! (`LELEKA_SM120_FUSED_QSA_PRELUDE`, off by default; docs/experiments/verify-qsa-fused-prelude.md).
//!
//! The literal window records, per QSA layer and window row, `mtp_original_append` (K/V into the INT8 pools) and
//! `verify_qsa_append_analytic` (the indexer key), plus one tail snapshot copy before the first row: `2 n + 1`
//! launches.
//! With the switch on:
//!
//! * `leleka_verify_qsa_kv_rows` (`original_verify_window_qsa_kv_rows.cu`, precise math) is the n `mtp_original_append`
//!   launches with the rows along the grid (rows are independent: every row writes its own cell);
//! * `leleka_verify_qsa_index_rows` (`original_verify_window_qsa_index_rows.cu`, fast math like the Original indexer)
//!   is the tail snapshot and the n `verify_qsa_append_analytic` launches as one chain in one CTA (row r + 1 reads what
//!   row r wrote).
//!
//! The two stay separate launches because they differ in math mode and because the QSA side streams
//! (`SIDE_QSA`) run the indexer chain beside the K/V chain: each launch sits where the launches it replaces sit.
//! The plans are pure (addresses in, one `Launch` out); the kernel arguments are by-value structs of u64 words.
use super::super::kernels::{A, AssetSpec, Launch, LaunchExtent};
use super::OriginalVerifyQsaKvBinding;
use crate::{Error, Result};

pub(crate) const E_KV_ROWS: &str = "leleka_verify_qsa_kv_rows";
pub(crate) const E_INDEX_ROWS: &str = "leleka_verify_qsa_index_rows";

/// `original_verify_window_qsa_kv_rows.cu`, precise math (the recipe of `mtp_original_kv.ptx`), nvcc 13.2.86, sealed
/// with `scripts/gpu-bringup` (extra-seal-plan.json, group verify-qsa-prelude). `resolve` keeps the switch inert while
/// a pin does not match its bytes.
pub(crate) static KV_ROWS: AssetSpec = AssetSpec {
    name: "original_verify_window_qsa_kv_rows.ptx",
    ptx: concat!(include_str!("../../original_verify_window_qsa_kv_rows.ptx"), "\0").as_bytes(),
    sha: [
        217, 24, 52, 136, 189, 9, 207, 86, 34, 6, 137, 55, 116, 152, 82, 81, 123, 82, 109, 46, 201, 207, 91, 113, 81,
        42, 29, 254, 208, 161, 219, 133,
    ],
    entries: &[E_KV_ROWS],
    unsealed: "Original verifier asset unsealed: original_verify_window_qsa_kv_rows.ptx (fused K/V append rows)",
};

/// `original_verify_window_qsa_index_rows.cu`, fast math like `original_verify_qsa.ptx`; nvcc 13.2.86, sealed as
/// `KV_ROWS`.
pub(crate) static INDEX_ROWS: AssetSpec = AssetSpec {
    name: "original_verify_window_qsa_index_rows.ptx",
    ptx: concat!(include_str!("../../original_verify_window_qsa_index_rows.ptx"), "\0").as_bytes(),
    sha: [
        113, 219, 156, 79, 31, 64, 14, 200, 110, 124, 241, 140, 177, 124, 53, 4, 138, 238, 50, 70, 215, 152, 40, 219,
        112, 252, 43, 86, 45, 44, 213, 125,
    ],
    entries: &[E_INDEX_ROWS],
    unsealed: "Original verifier asset unsealed: original_verify_window_qsa_index_rows.ptx (fused indexer append rows)",
};

/// `kStepCount` of the step rows: the words between two window rows of the "step" span.
const STEP_WORDS: usize = 4;
/// Threads of both kernels (`THREADS` of the .cu files).
const THREADS: u32 = 256;
/// The key width of the indexer image (`D` of the .cu file) and the INT8 scale group (`KV_GROUP`).
const INDEX_DIM: usize = 128;
const KV_GROUP: usize = 64;

/// The modules a window needs when the switch is on.
pub(crate) fn assets(on: bool) -> Vec<&'static AssetSpec> {
    if on { vec![&KV_ROWS, &INDEX_ROWS] } else { Vec::new() }
}

/// Both modules are sealed (their pins match their bytes).
pub(crate) fn sealed() -> bool {
    KV_ROWS.sealed().is_ok() && INDEX_ROWS.sealed().is_ok()
}

/// The switch as the window records it: requested, and the sealed modules exist. An unsealed module keeps the literal
/// launches (fail closed), and says so once.
pub(crate) fn resolve(requested: bool) -> bool {
    let on = requested && sealed();
    static SAID: std::sync::Once = std::sync::Once::new();
    if requested && !on {
        SAID.call_once(|| eprintln!("leleka-serve fused QSA prelude: refused (PTX not sealed), per-row launches kept"));
    }
    on
}

fn pack(low: u32, high: u32) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}
fn pack_i32(low: usize, high: usize) -> Result<u64> {
    let int = |v: usize| i32::try_from(v).map(|v| v as u32).map_err(|_| Error::InvalidQwenShape);
    Ok(pack(int(low)?, int(high)?))
}
fn pack_f32(low: f32, high: f32) -> u64 {
    pack(low.to_bits(), high.to_bits())
}

/// Where the K/V rows of one launch live: the first step row, the first K and V rows, and how many rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvRowsOperands {
    pub step: u64,
    pub kcur: u64,
    pub vcur: u64,
    pub rows: usize,
}

/// The cache shape the K/V rows append into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvRowsShape {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
}

/// `rows` x `mtp_original_append` as one launch: grid (rows * 2 * kv_heads), 256 threads.
pub(crate) fn plan_kv_rows(kv: &OriginalVerifyQsaKvBinding, ops: KvRowsOperands, shape: KvRowsShape) -> Result<Launch> {
    let KvRowsShape { kv_heads, head_dim, page_size } = shape;
    if ops.rows == 0 || kv_heads == 0 || head_dim == 0 || head_dim % KV_GROUP != 0 || page_size == 0 {
        return Err(Error::InvalidQwenShape);
    }
    let [k_q, v_q, k_scale, v_scale] = kv.resident;
    let [host_k_q, host_v_q, host_k_scale, host_v_scale] = kv.host;
    let words = vec![
        k_q,
        v_q,
        k_scale,
        v_scale,
        kv.table,
        host_k_q,
        host_v_q,
        host_k_scale,
        host_v_scale,
        ops.step,
        ops.kcur,
        ops.vcur,
        pack_i32(kv_heads, head_dim)?,
        pack_i32(page_size, STEP_WORDS)?,
        pack_i32(kv_heads * head_dim, ops.rows)?,
    ];
    let blocks = u32::try_from(ops.rows * 2 * kv_heads).map_err(|_| Error::InvalidQwenShape)?;
    Launch::new(&KV_ROWS, E_KV_ROWS, LaunchExtent::new([blocks, 1, 1], [THREADS, 1, 1], 0), vec![A::Words(words)])
}

/// The RoPE constants of the indexer keys (`OriginalVerifyRope`, analytic variant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct IndexRope {
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub corr_low: f32,
    pub corr_high: f32,
    pub ext_factor: f32,
    pub magnitude: f32,
}

/// The fixed addresses of one layer's retained index image and its key norm (what `append_plan` binds for every row):
/// `positions` is 0 without a retained position table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct IndexImage {
    pub tail: u64,
    pub dead: u64,
    pub pooled: u64,
    pub block_pos: u64,
    pub gamma: u64,
    pub positions: u64,
    pub rope: IndexRope,
}

/// The window rows of one indexer launch: the raw key rows, the step rows, the snapshot destination (0: no snapshot,
/// every row group but the first) and the cell limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndexRowsOperands {
    pub raw: u64,
    pub step: u64,
    pub snapshot: u64,
    pub rows: usize,
    pub max_cells: usize,
}

/// The tail snapshot and `rows` x `verify_qsa_append_analytic` as one launch: one CTA of 256 threads.
pub(crate) fn plan_index_rows(image: &IndexImage, ops: IndexRowsOperands) -> Result<Launch> {
    if ops.rows == 0 || ops.max_cells == 0 {
        return Err(Error::InvalidQwenShape);
    }
    let r = &image.rope;
    let words = vec![
        ops.raw,
        ops.step,
        image.tail,
        image.dead,
        image.pooled,
        image.block_pos,
        image.gamma,
        image.positions,
        ops.snapshot,
        ops.rows as u64,
        ops.max_cells as u64,
        pack_f32(1e-6, r.theta_scale),
        pack_f32(r.freq_scale, r.corr_low),
        pack_f32(r.corr_high, r.ext_factor),
        pack_f32(r.magnitude, 0.0),
    ];
    Launch::new(&INDEX_ROWS, E_INDEX_ROWS, LaunchExtent::new([1, 1, 1], [THREADS, 1, 1], 0), vec![A::Words(words)])
}

/// The indexer key width the kernel is written for.
pub(crate) fn index_dim_supported(index_dim: usize) -> bool {
    index_dim == INDEX_DIM
}

#[cfg(test)]
#[path = "../../original_verify_window_qsa/fused_prelude/tests.rs"]
mod tests;
