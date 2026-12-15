//! Launch planners of the projection family: q8_1 quantization, native MMVQ and BF16 GEMV (extents, strides, kernel
//! entry choice), and the window projection producers. Pure addresses in, Launch out.

use super::{
    A, ArenaMap, AssetSpec, BF16, BF16_ENTRIES, Error, GdnProjectionAddrs, HEAD_IQ, HEAD_NATIVE, Launch, LaunchExtent,
    NativeHeadDispatch, NativeWeight, OriginalVerifyGeometry, Projection, QsaProjectionAddrs, QuantSource, Result,
    Rows, gdn_index, native_head_row_bytes, qsa_index,
};

/// Bytes of one q8_1-quantized activation row of `n_in` elements (`n_in/32` blocks of 36).
pub(crate) const fn q8_1_row_bytes(n_in: usize) -> usize {
    n_in / 32 * 36
}
/// The ggml type of a BF16 matrix.
const BF16_KIND: u32 = 30;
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
    if n_in == 0 || !n_in.is_multiple_of(32) || !(1..=8).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    let total = n_in * rows;
    let count = i32::try_from(total).map_err(|_| Error::InvalidSize)?;
    Launch::new(
        &HEAD_NATIVE,
        "head_quant",
        LaunchExtent::new([total.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0),
        vec![A::P(x), A::P(xq), A::I32(count)],
    )
}

/// A device row-major operand: the address of its first row and the distance between consecutive rows, in elements.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StridedRows {
    pub address: u64,
    pub stride: usize,
}
impl StridedRows {
    /// The operand at `address` whose rows are `stride` elements apart.
    #[inline]
    pub(crate) const fn new(address: u64, stride: usize) -> Self {
        Self { address, stride }
    }
}

/// The extents of one BF16 GEMV: input width, output width and the number of token rows (1..=8).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bf16GemvExtents {
    pub n_in: usize,
    pub n_out: usize,
    pub n_tok: usize,
}
impl Bf16GemvExtents {
    /// A GEMV of `n_tok` rows from `n_in` inputs to `n_out` outputs.
    #[inline]
    pub(crate) const fn new(n_in: usize, n_out: usize, n_tok: usize) -> Self {
        Self { n_in, n_out, n_tok }
    }
}

/// The extents of one native MMVQ: input width, output width and the number of activation rows (1..=8).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MmvqExtents {
    pub n_in: usize,
    pub n_out: usize,
    pub rows: usize,
}
impl MmvqExtents {
    /// An MMVQ of `rows` activation rows from `n_in` inputs to `n_out` outputs.
    #[inline]
    pub(crate) const fn new(n_in: usize, n_out: usize, rows: usize) -> Self {
        Self { n_in, n_out, rows }
    }
}

/// The window projection to plan: which projection of which layer, over which rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowProjectionSite {
    pub layer: usize,
    pub projection: Projection,
    pub rows: Rows,
}

/// `native_mmvq(type, w, xq, y, n_in, n_out, rows)`. `y` rows are `n_out` floats apart, `xq` rows
/// `q8_1_row_bytes(n_in)` apart (the layout `plan_quantize_q8_1` writes).
pub(crate) fn plan_mmvq(
    w: &NativeWeight,
    xq: u64,
    y: u64,
    extents: MmvqExtents,
    dispatch: NativeHeadDispatch,
) -> Result<Launch> {
    let MmvqExtents { n_in, n_out, rows } = extents;
    let (n_in32, n_out32) = mmvq_extents(n_in, n_out, rows)?;
    let (entry, grid, block, iq) = crate::native_head_dispatch::head_dispatch(w.ty, n_in, n_out, rows, dispatch)?;
    let mut args = vec![A::P(w.data)];
    if iq {
        args.push(A::U64(native_head_row_bytes(w.ty, n_in)? as u64));
    }
    args.extend([A::P(xq), A::P(y), A::I32(n_in32), A::I32(n_out32)]);
    if iq {
        args.push(A::I32(rows as i32));
    }
    Launch::new(mmvq_asset(w.ty), entry, LaunchExtent::new(grid, block, 0), args)
}

/// The shape check of `plan_mmvq` and the `i32` kernel extents `(n_in, n_out)`.
fn mmvq_extents(n_in: usize, n_out: usize, rows: usize) -> Result<(i32, i32)> {
    if n_in == 0 || !n_in.is_multiple_of(32) || n_out == 0 || !(1..=8).contains(&rows) {
        return Err(Error::InvalidQwenShape);
    }
    Ok((i32::try_from(n_in).map_err(|_| Error::InvalidSize)?, i32::try_from(n_out).map_err(|_| Error::InvalidSize)?))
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
pub(super) fn multi_entry(block: u32, nt: u32) -> Result<&'static str> {
    let needle = format!("mmvf_multi_kernelILi{block}ELi{nt}EE");
    BF16_ENTRIES.iter().copied().find(|e| e.contains(&needle)).ok_or(Error::UnsupportedQwenOperation)
}
pub(super) fn single_entry(block: u32) -> Result<&'static str> {
    let name = format!("mtp_full_mmvf{block}");
    BF16_ENTRIES.iter().copied().find(|e| **e == *name).ok_or(Error::UnsupportedQwenOperation)
}

fn bf16_gemv_shape_ok(x: u64, ldx: usize, (n_in, n_out): (usize, usize), n_tok: usize) -> bool {
    (1..=8).contains(&n_tok) && n_in != 0 && n_in % 2 == 0 && n_out != 0 && ldx.is_multiple_of(2) && x.is_multiple_of(8)
}

/// `bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok)` (1..=8 rows; one row with
/// `ldy >= n_out` is `bf16_gemv_fp32_mmvf`). Strides are in elements.
pub(crate) fn plan_bf16_gemv(x: StridedRows, w: u64, y: StridedRows, extents: Bf16GemvExtents) -> Result<Launch> {
    let (StridedRows { address: x, stride: ldx }, StridedRows { address: y, stride: ldy }) = (x, y);
    let Bf16GemvExtents { n_in, n_out, n_tok } = extents;
    if !bf16_gemv_shape_ok(x, ldx, (n_in, n_out), n_tok) {
        return Err(Error::InvalidQwenShape);
    }
    let (n_in32, grid) =
        (i32::try_from(n_in).map_err(|_| Error::InvalidSize)?, u32::try_from(n_out).map_err(|_| Error::InvalidSize)?);
    let block = mmvf_block_size(n_in);
    if n_tok == 1 && ldy >= n_out {
        let args = vec![A::P(x), A::P(w), A::P(y), A::I32(n_in32)];
        return Launch::new(&BF16, single_entry(block)?, LaunchExtent::new([grid, 1, 1], [block, 1, 1], 0), args);
    }
    let nt = if n_tok <= 4 { 4 } else { 8 };
    let (ldx, ldy, n_tok) = (A::I64(ldx as i64), A::I64(ldy as i64), A::I32(n_tok as i32));
    let args = vec![A::P(x), ldx, A::P(w), A::P(y), ldy, A::I32(n_in32), n_tok];
    Launch::new(&BF16, multi_entry(block, nt)?, LaunchExtent::new([grid, 1, 1], [block, 1, 1], 0), args)
}

// ------------------------------------------------------------------------------------------------
// The window's projection producers: `quantize_q8_1` and `mmvq` of `record_window`.
// ------------------------------------------------------------------------------------------------

/// Elements of one activation row for each `QuantSource` and the arena span holding it.
pub(super) const fn quant_source_span(source: QuantSource) -> &'static str {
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
    arena: &(impl ArenaMap + ?Sized),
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
pub(super) fn projection_shape(
    geo: &OriginalVerifyGeometry,
    projection: Projection,
    layer: usize,
) -> Result<(usize, usize, &'static str, usize)> {
    let gdn = gdn_index(layer);
    let qsa = qsa_index(layer);
    match projection {
        Projection::GdnQkv | Projection::GdnGate | Projection::GdnOut if gdn.is_some() => {
            gdn_projection_shape(geo, projection)
        }
        Projection::QsaK | Projection::QsaV | Projection::QsaQ | Projection::QsaOut if qsa.is_some() => {
            qsa_projection_shape(geo, projection)
        }
        _ => Err(Error::InvalidQwenShape),
    }
}
/// `projection_shape` of a GDN projection on a GDN layer.
fn gdn_projection_shape(
    geo: &OriginalVerifyGeometry,
    projection: Projection,
) -> Result<(usize, usize, &'static str, usize)> {
    let (n, zv, ch) = (geo.n, geo.value_heads * 128, geo.channels);
    match projection {
        Projection::GdnQkv => Ok((n, ch, "qkv_L", ch)),
        Projection::GdnGate => Ok((n, zv, "z", zv)),
        Projection::GdnOut => Ok((zv, n, "bo", n)),
        _ => Err(Error::InvalidQwenShape),
    }
}
/// `projection_shape` of a QSA projection on a QSA layer.
fn qsa_projection_shape(
    geo: &OriginalVerifyGeometry,
    projection: Projection,
) -> Result<(usize, usize, &'static str, usize)> {
    let n = geo.n;
    match projection {
        Projection::QsaK => Ok((n, geo.kv_heads * geo.head_dim, "kcur", geo.kv_heads * geo.head_dim)),
        Projection::QsaV => Ok((n, geo.kv_heads * geo.head_dim, "vcur", geo.kv_heads * geo.head_dim)),
        Projection::QsaQ => Ok((n, geo.heads * 2 * geo.head_dim, "qfull", geo.heads * 2 * geo.head_dim)),
        Projection::QsaOut => Ok((geo.heads * geo.head_dim, n, "bo", n)),
        _ => Err(Error::InvalidQwenShape),
    }
}
/// Rows of the layer-major retained banks (`qkv_L`) a GDN layer owns: `gdn_index * max_t`.
pub(super) fn projection_first_row(
    geo: &OriginalVerifyGeometry,
    projection: Projection,
    layer: usize,
    begin: usize,
) -> usize {
    match (projection, gdn_index(layer)) {
        (Projection::GdnQkv, Some(g)) => g * geo.max_t + begin,
        _ => begin,
    }
}

/// `native_mmvq(type, w, xq_, y + tb*rows_stride, n_in, n_out, n)`: the weight reads the q8_1 rows the
/// preceding `plan_window_quantize` left at the start of `xq_`. A BF16 sparse-attention K or V weight is instead
/// the `bf16_gemv` of the float rows of `mixed_`.
pub(crate) fn plan_window_mmvq(
    arena: &(impl ArenaMap + ?Sized),
    geo: &OriginalVerifyGeometry,
    site: WindowProjectionSite,
    weight: &NativeWeight,
    dispatch: NativeHeadDispatch,
) -> Result<Launch> {
    let WindowProjectionSite { layer, projection, rows } = site;
    let (n_in, n_out, y_span, stride) = projection_shape(geo, projection, layer)?;
    let n = rows.len();
    if rows.is_empty() || rows.end > geo.max_t {
        return Err(Error::InvalidQwenShape);
    }
    let first = projection_first_row(geo, projection, layer, rows.begin);
    let y = arena.span(y_span, first * stride * 4, n * n_out * 4)?;
    if weight.ty == BF16_KIND && matches!(projection, Projection::QsaK | Projection::QsaV) {
        let x = arena.span("mixed", rows.begin * n_in * 4, n * n_in * 4)?;
        let (x, y) = (StridedRows::new(x, n_in), StridedRows::new(y, stride));
        return plan_bf16_gemv(x, weight.data, y, Bf16GemvExtents::new(n_in, n_out, n));
    }
    let xq = arena.span("xq", 0, n * q8_1_row_bytes(n_in))?;
    plan_mmvq(weight, xq, y, MmvqExtents::new(n_in, n_out, n), dispatch)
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
/// Bytes of a native matrix of `n_out` rows by `n_in` columns of ggml `kind`.
pub(crate) fn native_matrix_bytes(kind: u32, n_in: usize, n_out: usize) -> Result<usize> {
    native_head_row_bytes(kind, n_in)?.checked_mul(n_out).ok_or(Error::InvalidSize)
}
