//! Original ggml_quantize_chunk/type-trait adapter for numerical bench/conversion.
//! No weight/source/binding certificate is created by encoding a float slice.
use super::rust_ggml::Kind;
use super::{Error, Result};
pub fn requires_imatrix(kind: Kind) -> bool {
    matches!(kind, Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq1S)
}
pub fn quantize_init(kind: Kind) -> Result<()> {
    super::rust_weight_iq::init(kind)
}
pub fn quantize_free() -> Result<()> {
    for k in [Kind::Iq2Xxs, Kind::Iq2Xs, Kind::Iq2S, Kind::Iq1S, Kind::Iq1M, Kind::Iq3Xxs, Kind::Iq3S] {
        super::rust_weight_iq::free(k)?;
    }
    Ok(())
}
fn validate(kind: Kind, x: &[f32], y: &[u8], imatrix: Option<&[f32]>) -> Result<()> {
    if x.is_empty()
        || y.len() != kind.row_bytes(x.len())?
        || imatrix.is_some_and(|w| w.len() != x.len())
        || requires_imatrix(kind) && imatrix.is_none()
    {
        return Err(Error::Shape);
    }
    if x.iter().any(|x| !x.is_finite()) || imatrix.is_some_and(|w| w.iter().any(|x| !x.is_finite() || *x < 0.0)) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
/// Reference model traits. IQ2_XXS/XS/IQ1_S have no unweighted reference;
/// callers use quantize_chunk with their actual required imatrix instead.
pub fn quantize_row_ref(kind: Kind, x: &[f32], y: &mut [u8]) -> Result<()> {
    validate(kind, x, y, None)?;
    quantize_init(kind)?;
    if !super::rust_weight_quant::row_without_iq(kind, x, y, None, true)? {
        super::rust_weight_iq::row(kind, x, y, None)?;
    }
    Ok(())
}
/// Whether the chunk start, row width and imatrix of a `quantize_chunk` call are consistent with the format.
fn chunk_arguments_ok(kind: Kind, start: usize, n_per_row: usize, imatrix: Option<&[f32]>) -> bool {
    !(n_per_row == 0
        || start % kind.block().0 != 0
        || start % n_per_row != 0
        || imatrix.is_some_and(|w| w.len() != n_per_row)
        || requires_imatrix(kind) && imatrix.is_none())
}
/// The element end, the output byte range and the row size of a chunk.
struct ChunkSpan {
    end: usize,
    at: usize,
    outend: usize,
    rowbytes: usize,
    bytes: usize,
}
fn chunk_span(kind: Kind, start: usize, nrows: usize, n_per_row: usize) -> Result<ChunkSpan> {
    let rowbytes = kind.row_bytes(n_per_row)?;
    let n = nrows.checked_mul(n_per_row).ok_or(Error::Shape)?;
    let end = start.checked_add(n).ok_or(Error::Shape)?;
    let at = (start / n_per_row).checked_mul(rowbytes).ok_or(Error::Shape)?;
    let bytes = nrows.checked_mul(rowbytes).ok_or(Error::Shape)?;
    let outend = at.checked_add(bytes).ok_or(Error::Shape)?;
    Ok(ChunkSpan { end, at, outend, rowbytes, bytes })
}
fn inputs_finite(x: &[f32], imatrix: Option<&[f32]>) -> bool {
    !(x.iter().any(|x| !x.is_finite()) || imatrix.is_some_and(|w| w.iter().any(|x| !x.is_finite() || *x < 0.0)))
}
fn quantize_rows(
    kind: Kind,
    src: &[f32],
    dst: &mut [u8],
    (n_per_row, rowbytes): (usize, usize),
    imatrix: Option<&[f32]>,
) -> Result<()> {
    for (x, y) in src.chunks_exact(n_per_row).zip(dst.chunks_exact_mut(rowbytes)) {
        if !super::rust_weight_quant::row_without_iq(kind, x, y, imatrix, false)? {
            super::rust_weight_iq::row(kind, x, y, imatrix)?;
        }
    }
    Ok(())
}
pub fn quantize_chunk(
    kind: Kind,
    src: &[f32],
    dst: &mut [u8],
    start: usize,
    nrows: usize,
    n_per_row: usize,
    imatrix: Option<&[f32]>,
) -> Result<usize> {
    if !chunk_arguments_ok(kind, start, n_per_row, imatrix) {
        return Err(Error::Shape);
    }
    let span = chunk_span(kind, start, nrows, n_per_row)?;
    if span.end > src.len() || span.outend > dst.len() {
        return Err(Error::Shape);
    }
    if !inputs_finite(&src[start..span.end], imatrix) {
        return Err(Error::NonFinite);
    }
    quantize_init(kind)?;
    let rows = (n_per_row, span.rowbytes);
    quantize_rows(kind, &src[start..span.end], &mut dst[span.at..span.outend], rows, imatrix)?;
    Ok(span.bytes)
}
