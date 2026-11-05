//! Shared projection primitives of the Verifier window (child of `original_verify`): the
//! Original `native_quantize_q8_1`, `native_mmvq` (every GGUF type the target carries) and
//! `bf16_gemv_fp32_mmvf(_multi)` as launch plans over sealed assets. Pure: addresses in,
//! `Launch`es out. Every family producer (GDN/QSA mixers, router, shared expert, head)
//! builds its matrix products from here, so the arithmetic is the Original kernel's.
//!
//! * quantize: `native_quantize_q8_1(x, xq, n_in, rows)` is ONE `head_quant` launch over
//!   `rows * n_in` contiguous elements (a 32-element block never straddles a row).
//! * mmvq: the head dispatch (`head_n{type}_*`, 1..=8 columns, IQ kinds through `head_i*`)
//!   with the activation rows `n_in/32*36` bytes apart and outputs `n_out` floats apart.
//! * bf16 gemv: `mtp_full_mmvf{B}` for one row, the `_multi_kernel<B, 4|8>` instantiation
//!   for 2..=8 rows (the weight row read once, every row its single-row order).
use super::kernels::{A, ArenaMap, AssetSpec, Launch};
use super::window_plan::{gdn_index, qsa_index};
use super::window_record::{Projection, QuantSource, Rows};
use super::OriginalVerifyGeometry;
use crate::{Context, DeviceBuffer};
use crate::native_head::native_head_row_bytes;
use crate::{Error, NativeHeadDispatch, Result};

#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;

const HEAD_NATIVE_ENTRIES:&[&str]=&[
    "head_quant", "head_n2_s0", "head_n2_s1", "head_n2_t2_large", "head_n2_t2_small", "head_n2_t2_upstream",
    "head_n2_t3_large", "head_n2_t3_small", "head_n2_t3_upstream", "head_n2_t4_large", "head_n2_t4_small",
    "head_n2_t4_upstream", "head_n2_t5_large", "head_n2_t5_small", "head_n2_t5_upstream", "head_n2_t6_large",
    "head_n2_t6_small", "head_n2_t6_upstream", "head_n2_t7_large", "head_n2_t7_small", "head_n2_t7_upstream",
    "head_n2_t8_large", "head_n2_t8_small", "head_n2_t8_upstream", "head_n6_s0", "head_n6_s1", "head_n6_t2_large",
    "head_n6_t2_small", "head_n6_t2_upstream", "head_n6_t3_large", "head_n6_t3_small", "head_n6_t3_upstream",
    "head_n6_t4_large", "head_n6_t4_small", "head_n6_t4_upstream", "head_n6_t5_large", "head_n6_t5_small",
    "head_n6_t5_upstream", "head_n6_t6_large", "head_n6_t6_small", "head_n6_t6_upstream", "head_n6_t7_large",
    "head_n6_t7_small", "head_n6_t7_upstream", "head_n6_t8_large", "head_n6_t8_small", "head_n6_t8_upstream",
    "head_n8_s0", "head_n8_s1", "head_n8_t2_large", "head_n8_t2_small", "head_n8_t2_upstream", "head_n8_t3_large",
    "head_n8_t3_small", "head_n8_t3_upstream", "head_n8_t4_large", "head_n8_t4_small", "head_n8_t4_upstream",
    "head_n8_t5_large", "head_n8_t5_small", "head_n8_t5_upstream", "head_n8_t6_large", "head_n8_t6_small",
    "head_n8_t6_upstream", "head_n8_t7_large", "head_n8_t7_small", "head_n8_t7_upstream", "head_n8_t8_large",
    "head_n8_t8_small", "head_n8_t8_upstream", "head_n20_s0", "head_n20_s1", "head_n20_t2_large", "head_n20_t2_small",
    "head_n20_t2_upstream", "head_n20_t3_large", "head_n20_t3_small", "head_n20_t3_upstream", "head_n20_t4_large",
    "head_n20_t4_small", "head_n20_t4_upstream", "head_n20_t5_large", "head_n20_t5_small", "head_n20_t5_upstream",
    "head_n20_t6_large", "head_n20_t6_small", "head_n20_t6_upstream", "head_n20_t7_large", "head_n20_t7_small",
    "head_n20_t7_upstream", "head_n20_t8_large", "head_n20_t8_small", "head_n20_t8_upstream", "head_n11_s0",
    "head_n11_s1", "head_n11_t2_large", "head_n11_t2_small", "head_n11_t2_upstream", "head_n11_t3_large",
    "head_n11_t3_small", "head_n11_t3_upstream", "head_n11_t4_large", "head_n11_t4_small", "head_n11_t4_upstream",
    "head_n11_t5_large", "head_n11_t5_small", "head_n11_t5_upstream", "head_n11_t6_large", "head_n11_t6_small",
    "head_n11_t6_upstream", "head_n11_t7_large", "head_n11_t7_small", "head_n11_t7_upstream", "head_n11_t8_large",
    "head_n11_t8_small", "head_n11_t8_upstream", "head_n12_s0", "head_n12_s1", "head_n12_t2_large",
    "head_n12_t2_small", "head_n12_t2_upstream", "head_n12_t3_large", "head_n12_t3_small", "head_n12_t3_upstream",
    "head_n12_t4_large", "head_n12_t4_small", "head_n12_t4_upstream", "head_n12_t5_large", "head_n12_t5_small",
    "head_n12_t5_upstream", "head_n12_t6_large", "head_n12_t6_small", "head_n12_t6_upstream", "head_n12_t7_large",
    "head_n12_t7_small", "head_n12_t7_upstream", "head_n12_t8_large", "head_n12_t8_small", "head_n12_t8_upstream",
    "head_n13_s0", "head_n13_s1", "head_n13_t2_large", "head_n13_t2_small", "head_n13_t2_upstream",
    "head_n13_t3_large", "head_n13_t3_small", "head_n13_t3_upstream", "head_n13_t4_large", "head_n13_t4_small",
    "head_n13_t4_upstream", "head_n13_t5_large", "head_n13_t5_small", "head_n13_t5_upstream", "head_n13_t6_large",
    "head_n13_t6_small", "head_n13_t6_upstream", "head_n13_t7_large", "head_n13_t7_small", "head_n13_t7_upstream",
    "head_n13_t8_large", "head_n13_t8_small", "head_n13_t8_upstream", "head_n14_s0", "head_n14_s1",
    "head_n14_t2_large", "head_n14_t2_small", "head_n14_t2_upstream", "head_n14_t3_large", "head_n14_t3_small",
    "head_n14_t3_upstream", "head_n14_t4_large", "head_n14_t4_small", "head_n14_t4_upstream", "head_n14_t5_large",
    "head_n14_t5_small", "head_n14_t5_upstream", "head_n14_t6_large", "head_n14_t6_small", "head_n14_t6_upstream",
    "head_n14_t7_large", "head_n14_t7_small", "head_n14_t7_upstream", "head_n14_t8_large", "head_n14_t8_small",
    "head_n14_t8_upstream", "head_n23_s0", "head_n23_s1", "head_n23_t2_large", "head_n23_t2_small",
    "head_n23_t2_upstream", "head_n23_t3_large", "head_n23_t3_small", "head_n23_t3_upstream", "head_n23_t4_large",
    "head_n23_t4_small", "head_n23_t4_upstream", "head_n23_t5_large", "head_n23_t5_small", "head_n23_t5_upstream",
    "head_n23_t6_large", "head_n23_t6_small", "head_n23_t6_upstream", "head_n23_t7_large", "head_n23_t7_small",
    "head_n23_t7_upstream", "head_n23_t8_large", "head_n23_t8_small", "head_n23_t8_upstream", "head_n42_s0",
    "head_n42_s1", "head_n42_t2_large", "head_n42_t2_small", "head_n42_t2_upstream", "head_n42_t3_large",
    "head_n42_t3_small", "head_n42_t3_upstream", "head_n42_t4_large", "head_n42_t4_small", "head_n42_t4_upstream",
    "head_n42_t5_large", "head_n42_t5_small", "head_n42_t5_upstream", "head_n42_t6_large", "head_n42_t6_small",
    "head_n42_t6_upstream", "head_n42_t7_large", "head_n42_t7_small", "head_n42_t7_upstream", "head_n42_t8_large",
    "head_n42_t8_small", "head_n42_t8_upstream",
];
const HEAD_IQ_ENTRIES:&[&str]=&[
    "head_i7_old", "head_i16_old", "head_i16_c1", "head_i16_c2", "head_i16_c4", "head_i16_c8", "head_i17_old",
    "head_i17_c1", "head_i17_c2", "head_i17_c4", "head_i17_c8", "head_i18_old", "head_i18_c1", "head_i18_c2",
    "head_i18_c4", "head_i18_c8", "head_i21_old", "head_i21_c1", "head_i21_c2", "head_i21_c4", "head_i21_c8",
    "head_i22_old", "head_i22_c1", "head_i22_c2", "head_i22_c4", "head_i22_c8", "head_i29_old", "head_i29_c1",
    "head_i29_c2", "head_i29_c4", "head_i29_c8",
];
const BF16_ENTRIES:&[&str]=&[
    "mtp_full_mmvf32", "mtp_full_mmvf64", "mtp_full_mmvf96", "mtp_full_mmvf128", "mtp_full_mmvf160",
    "mtp_full_mmvf192", "mtp_full_mmvf224", "mtp_full_mmvf256",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi32ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi32ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi64ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi64ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi96ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi96ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi128ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi128ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi160ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi160ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi192ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi192ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi224ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi224ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi256ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi256ELi8EEEvPKflPKtPflii",
];

pub(crate) static HEAD_NATIVE: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_native.ptx",
    ptx: include_bytes!("mtp_original_full_head_native.ptx"),
    sha: [248,32,158,28,159,191,151,139,197,123,96,176,181,246,237,202,177,144,94,73,164,171,58,169,130,96,78,62,104,15,164,55],
    entries: HEAD_NATIVE_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_native.ptx (native MMVQ / q8_1 quantize)",
};
pub(crate) static HEAD_IQ: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_iq.ptx",
    ptx: include_bytes!("mtp_original_full_head_iq.ptx"),
    sha: [229,116,82,204,172,119,42,138,138,119,37,59,198,201,100,235,183,188,97,253,178,233,117,39,169,119,95,140,207,60,59,159],
    entries: HEAD_IQ_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_iq.ptx (IQ-type MMVQ)",
};
pub(crate) static BF16: AssetSpec = AssetSpec {
    name: "mtp_original_full_bf16.ptx",
    ptx: include_bytes!("mtp_original_full_bf16.ptx"),
    sha: [161,109,252,252,154,73,204,171,37,216,3,2,147,213,130,111,143,117,226,134,143,174,27,108,76,239,112,107,109,252,61,8],
    entries: BF16_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_bf16.ptx (bf16 MMVF)",
};

/// A native (GGUF-format) projection weight: the ggml type id and the device address of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeWeight {
    pub ty: u32,
    pub data: u64,
}

/// Bytes of one q8_1-quantized activation row of `n_in` elements (`n_in/32` blocks of 36).
pub(crate) const fn q8_1_row_bytes(n_in: usize) -> usize {
    n_in / 32 * 36
}
/// Kinds served by the IQ head kernels (`head_i*`); every other native kind is `head_n*`.
pub(crate) const fn is_iq_kind(kind: u32) -> bool {
    matches!(kind, 7 | 16 | 17 | 18 | 21 | 22 | 29)
}
/// Both native MMVQ head assets (the IQ one only serves IQ-typed weights).
pub(crate) fn mmvq_assets() -> Vec<&'static AssetSpec> {
    vec![&HEAD_NATIVE, &HEAD_IQ]
}
/// The sealed asset that serves `native_mmvq` for this ggml type.
pub(crate) fn mmvq_asset(kind: u32) -> &'static AssetSpec {
    if is_iq_kind(kind) { &HEAD_IQ } else { &HEAD_NATIVE }
}

/// `native_quantize_q8_1(x, xq, n_in, rows)`: one launch over all `rows * n_in` elements.
pub(crate) fn plan_quantize_q8_1(x: u64, xq: u64, n_in: usize, rows: usize) -> Result<Launch> {
    if n_in == 0 || n_in % 32 != 0 || !(1..=8).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    let total = n_in * rows;
    let count = i32::try_from(total).map_err(|_| Error::InvalidSize)?;
    Launch::new(&HEAD_NATIVE, "head_quant", [total.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, vec![A::P(x), A::P(xq), A::I32(count)])
}

/// `native_mmvq(type, w, xq, y, n_in, n_out, rows)`. `y` rows are `n_out` floats apart, `xq` rows
/// `q8_1_row_bytes(n_in)` apart (the layout `plan_quantize_q8_1` writes).
pub(crate) fn plan_mmvq(
    w: &NativeWeight,
    xq: u64,
    y: u64,
    n_in: usize,
    n_out: usize,
    rows: usize,
    dispatch: NativeHeadDispatch,
) -> Result<Launch> {
    if n_in == 0 || n_in % 32 != 0 || n_out == 0 || !(1..=8).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    let (n_in32, n_out32) = (i32::try_from(n_in).map_err(|_| Error::InvalidSize)?, i32::try_from(n_out).map_err(|_| Error::InvalidSize)?);
    let (entry, grid, block, iq) = head_dispatch::head_dispatch(w.ty, n_in, n_out, rows, dispatch)?;
    let mut args = vec![A::P(w.data)];
    if iq {
        args.push(A::U64(native_head_row_bytes(w.ty, n_in)? as u64));
    }
    args.extend([A::P(xq), A::P(y), A::I32(n_in32), A::I32(n_out32)]);
    if iq {
        args.push(A::I32(rows as i32));
    }
    Launch::new(mmvq_asset(w.ty), entry, grid, block, 0, args)
}

/// `mmvf_block_size`: the block (32..=256 in steps of 32) with the fewest weight-row iterations.
pub(crate) const fn mmvf_block_size(n_in: usize) -> u32 {
    let mut best = 32usize;
    let mut best_iterations = n_in.div_ceil(64);
    let mut candidate = 64usize;
    while candidate <= 256 {
        let iterations = n_in.div_ceil(2 * candidate);
        if iterations < best_iterations {
            best_iterations = iterations;
            best = candidate;
        }
        candidate += 32;
    }
    best as u32
}
fn multi_entry(block: u32, nt: u32) -> Result<&'static str> {
    let needle = format!("mmvf_multi_kernelILi{block}ELi{nt}EE");
    BF16_ENTRIES.iter().copied().find(|e| e.contains(&needle)).ok_or(Error::UnsupportedQwenOperation)
}
fn single_entry(block: u32) -> Result<&'static str> {
    let name = format!("mtp_full_mmvf{block}");
    BF16_ENTRIES.iter().copied().find(|e| **e == *name).ok_or(Error::UnsupportedQwenOperation)
}

/// `bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok)` (1..=8 rows; one row with
/// `ldy >= n_out` is `bf16_gemv_fp32_mmvf`). Strides are in elements.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_bf16_gemv(
    x: u64,
    ldx: usize,
    w: u64,
    y: u64,
    ldy: usize,
    n_in: usize,
    n_out: usize,
    n_tok: usize,
) -> Result<Launch> {
    if !(1..=8).contains(&n_tok) || n_in == 0 || n_in % 2 != 0 || n_out == 0 || ldx % 2 != 0 || x % 8 != 0 {
        return Err(Error::InvalidQwenShape);
    }
    let (n_in32, grid) = (i32::try_from(n_in).map_err(|_| Error::InvalidSize)?, u32::try_from(n_out).map_err(|_| Error::InvalidSize)?);
    let block = mmvf_block_size(n_in);
    if n_tok == 1 && ldy >= n_out {
        return Launch::new(&BF16, single_entry(block)?, [grid, 1, 1], [block, 1, 1], 0, vec![A::P(x), A::P(w), A::P(y), A::I32(n_in32)]);
    }
    let nt = if n_tok <= 4 { 4 } else { 8 };
    Launch::new(
        &BF16,
        multi_entry(block, nt)?,
        [grid, 1, 1],
        [block, 1, 1],
        0,
        vec![A::P(x), A::I64(ldx as i64), A::P(w), A::P(y), A::I64(ldy as i64), A::I32(n_in32), A::I32(n_tok as i32)],
    )
}


// ------------------------------------------------------------------------------------------------
// The window's projection producers: `quantize_q8_1` and `mmvq` of `record_window`.
// ------------------------------------------------------------------------------------------------

/// Elements of one activation row for each `QuantSource` and the arena span holding it.
const fn quant_source_span(source: QuantSource) -> &'static str {
    match source {
        QuantSource::Mixed => "mixed",
        QuantSource::GdnY => "y",
        QuantSource::Attention => "attn32",
    }
}
/// Floats per activation row of a quantization source: `mixed_` N, GDN `y_` ssm_value_dim,
/// QSA `attn32_` n_head * head_dim.
pub(crate) fn quant_source_width(geo: &OriginalVerifyGeometry, source: QuantSource) -> usize {
    match source {
        QuantSource::Mixed => geo.n,
        QuantSource::GdnY => geo.value_heads * 128,
        QuantSource::Attention => geo.heads * geo.head_dim,
    }
}

/// `native_quantize_q8_1(src + tb*width, xq_, width, n)`: the group's rows are quantized into the
/// START of `xq_` (every group overwrites it; the MMVQs that follow read it from row 0).
pub(crate) fn plan_window_quantize(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    source: QuantSource,
    rows: Rows,
) -> Result<Launch> {
    let width = quant_source_width(geo, source);
    let n = rows.len();
    if rows.is_empty() || rows.end > geo.max_t {
        return Err(Error::InvalidQwenShape);
    }
    let x = arena.span(quant_source_span(source), rows.begin * width * 4, n * width * 4)?;
    let xq = arena.span("xq", 0, n * q8_1_row_bytes(width))?;
    plan_quantize_q8_1(x, xq, width, n)
}

/// `(input width, output width, y span, y row stride in floats)` of one window projection on `layer`.
fn projection_shape(
    geo: &OriginalVerifyGeometry,
    projection: Projection,
    layer: usize,
) -> Result<(usize, usize, &'static str, usize)> {
    let (n, zv, ch) = (geo.n, geo.value_heads * 128, geo.channels);
    let gdn = gdn_index(layer);
    let qsa = qsa_index(layer);
    match projection {
        Projection::GdnQkv if gdn.is_some() => Ok((n, ch, "qkv_L", ch)),
        Projection::GdnGate if gdn.is_some() => Ok((n, zv, "z", zv)),
        Projection::GdnOut if gdn.is_some() => Ok((zv, n, "bo", n)),
        Projection::QsaK if qsa.is_some() => Ok((n, geo.kv_heads * geo.head_dim, "kcur", geo.kv_heads * geo.head_dim)),
        Projection::QsaV if qsa.is_some() => Ok((n, geo.kv_heads * geo.head_dim, "vcur", geo.kv_heads * geo.head_dim)),
        Projection::QsaQ if qsa.is_some() => Ok((n, geo.heads * 2 * geo.head_dim, "qfull", geo.heads * 2 * geo.head_dim)),
        Projection::QsaOut if qsa.is_some() => Ok((geo.heads * geo.head_dim, n, "bo", n)),
        _ => Err(Error::InvalidQwenShape),
    }
}
/// Rows of the layer-major retained banks (`qkv_L`) a GDN layer owns: `gdn_index * max_t`.
fn projection_first_row(geo: &OriginalVerifyGeometry, projection: Projection, layer: usize, begin: usize) -> usize {
    match (projection, gdn_index(layer)) {
        (Projection::GdnQkv, Some(g)) => g * geo.max_t + begin,
        _ => begin,
    }
}

/// `native_mmvq(type, w, xq_, y + tb*rows_stride, n_in, n_out, n)`: the weight reads the q8_1 rows the
/// preceding `plan_window_quantize` left at the start of `xq_`.
pub(crate) fn plan_window_mmvq(
    arena: &dyn ArenaMap,
    geo: &OriginalVerifyGeometry,
    layer: usize,
    projection: Projection,
    weight: &NativeWeight,
    rows: Rows,
    dispatch: NativeHeadDispatch,
) -> Result<Launch> {
    let (n_in, n_out, y_span, stride) = projection_shape(geo, projection, layer)?;
    let n = rows.len();
    if rows.is_empty() || rows.end > geo.max_t {
        return Err(Error::InvalidQwenShape);
    }
    let first = projection_first_row(geo, projection, layer, rows.begin);
    let y = arena.span(y_span, first * stride * 4, n * n_out * 4)?;
    let xq = arena.span("xq", 0, n * q8_1_row_bytes(n_in))?;
    plan_mmvq(weight, xq, y, n_in, n_out, n, dispatch)
}

/// One native projection weight with its buffer, as the runtime hands it over.
pub struct OriginalVerifyNativeMatrix<'a, 'ctx> {
    pub kind: u32,
    pub buffer: &'a DeviceBuffer<'ctx>,
}
/// `attn_qkv.weight`, `attn_gate.weight`, `ssm_out.weight` of one GDN layer.
pub struct OriginalVerifyGdnProjections<'a, 'ctx> {
    pub qkv: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub gate: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub out: OriginalVerifyNativeMatrix<'a, 'ctx>,
}
/// `attn_k.weight`, `attn_v.weight`, `attn_q.weight`, `attn_output.weight` of one QSA layer.
pub struct OriginalVerifyQsaProjections<'a, 'ctx> {
    pub k: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub v: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub q: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub out: OriginalVerifyNativeMatrix<'a, 'ctx>,
}
/// Addresses of a GDN layer's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnProjectionAddrs {
    pub qkv: NativeWeight,
    pub gate: NativeWeight,
    pub out: NativeWeight,
}
/// Addresses of a QSA layer's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QsaProjectionAddrs {
    pub k: NativeWeight,
    pub v: NativeWeight,
    pub q: NativeWeight,
    pub out: NativeWeight,
}
impl GdnProjectionAddrs {
    pub(crate) fn get(&self, projection: Projection) -> Result<NativeWeight> {
        match projection {
            Projection::GdnQkv => Ok(self.qkv),
            Projection::GdnGate => Ok(self.gate),
            Projection::GdnOut => Ok(self.out),
            _ => Err(Error::InvalidQwenShape),
        }
    }
}
impl QsaProjectionAddrs {
    pub(crate) fn get(&self, projection: Projection) -> Result<NativeWeight> {
        match projection {
            Projection::QsaK => Ok(self.k),
            Projection::QsaV => Ok(self.v),
            Projection::QsaQ => Ok(self.q),
            Projection::QsaOut => Ok(self.out),
            _ => Err(Error::InvalidQwenShape),
        }
    }
}

/// The 36 GDN and 12 QSA layers' native projection matrices (the Original `native_of(...)` weights).
/// Sizes are exact: `n_out` rows of `native_head_row_bytes(kind, n_in)`.
pub struct OriginalVerifyProjBinding<'a, 'ctx> {
    gdn: Vec<OriginalVerifyGdnProjections<'a, 'ctx>>,
    qsa: Vec<OriginalVerifyQsaProjections<'a, 'ctx>>,
}
/// Bytes of a native matrix of `n_out` rows by `n_in` columns of ggml `kind`.
pub(crate) fn native_matrix_bytes(kind: u32, n_in: usize, n_out: usize) -> Result<usize> {
    native_head_row_bytes(kind, n_in)?.checked_mul(n_out).ok_or(Error::InvalidSize)
}
fn admit_matrix(
    context: &Context<'_>,
    m: &OriginalVerifyNativeMatrix<'_, '_>,
    n_in: usize,
    n_out: usize,
) -> Result<NativeWeight> {
    let bytes = native_matrix_bytes(m.kind, n_in, n_out)?;
    Ok(NativeWeight { ty: m.kind, data: super::admit(context, m.buffer, bytes)? })
}
impl<'a, 'ctx> OriginalVerifyProjBinding<'a, 'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        geometry: &OriginalVerifyGeometry,
        gdn: Vec<OriginalVerifyGdnProjections<'a, 'ctx>>,
        qsa: Vec<OriginalVerifyQsaProjections<'a, 'ctx>>,
    ) -> Result<Self> {
        if gdn.len() != 36 || qsa.len() != 12 {
            return Err(Error::InvalidQwenShape);
        }
        let this = Self { gdn, qsa };
        for i in 0..36 {
            this.gdn_addrs(context, geometry, i)?;
        }
        for i in 0..12 {
            this.qsa_addrs(context, geometry, i)?;
        }
        Ok(this)
    }
    pub(crate) fn gdn_addrs(&self, context: &Context<'_>, geo: &OriginalVerifyGeometry, gdn_index: usize) -> Result<GdnProjectionAddrs> {
        let m = self.gdn.get(gdn_index).ok_or(Error::InvalidQwenShape)?;
        let zv = geo.value_heads * 128;
        Ok(GdnProjectionAddrs {
            qkv: admit_matrix(context, &m.qkv, geo.n, geo.channels)?,
            gate: admit_matrix(context, &m.gate, geo.n, zv)?,
            out: admit_matrix(context, &m.out, zv, geo.n)?,
        })
    }
    pub(crate) fn qsa_addrs(&self, context: &Context<'_>, geo: &OriginalVerifyGeometry, qsa_index: usize) -> Result<QsaProjectionAddrs> {
        let m = self.qsa.get(qsa_index).ok_or(Error::InvalidQwenShape)?;
        let kv = geo.kv_heads * geo.head_dim;
        Ok(QsaProjectionAddrs {
            k: admit_matrix(context, &m.k, geo.n, kv)?,
            v: admit_matrix(context, &m.v, geo.n, kv)?,
            q: admit_matrix(context, &m.q, geo.n, geo.heads * 2 * geo.head_dim)?,
            out: admit_matrix(context, &m.out, geo.heads * geo.head_dim, geo.n)?,
        })
    }
    /// Every sealed asset the bound projection types need (the IQ kernels only when an IQ type is bound).
    pub(crate) fn assets(&self) -> Vec<&'static AssetSpec> {
        let mut out = vec![&HEAD_NATIVE];
        let iq = self.gdn.iter().any(|m| [&m.qkv, &m.gate, &m.out].iter().any(|x| is_iq_kind(x.kind)))
            || self.qsa.iter().any(|m| [&m.k, &m.v, &m.q, &m.out].iter().any(|x| is_iq_kind(x.kind)));
        if iq {
            out.push(&HEAD_IQ);
        }
        out
    }
}

#[cfg(test)]
#[path = "original_verify_window_proj/tests.rs"]
mod tests;
