//! Moved out of the parent module by STRA-338: fn sealed_ptx, fn message, fn first, fn native_parity_iq_supported, fn native_parity_embed_supported, fn native_parity_row_bytes ....

#[allow(unused_imports)]
use super::*;

pub(super) fn sealed_ptx() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../native_parity.ptx"), "\0").as_bytes(), SEALED_PTX_PIN)
}
pub(super) fn message<T>(r: Result<T>) -> BenchResult<T> {
    r.map_err(|e| e.to_string())
}
pub(super) fn first<T>(primary: BenchResult<T>, secondary: BenchResult<()>) -> BenchResult<T> {
    match (primary, secondary) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e),
        (Ok(v), Ok(())) => Ok(v),
    }
}
pub fn native_parity_iq_supported(t: i32) -> bool {
    matches!(
        t,
        16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42 | 11 | 12 | 13 | 7 | 8
    )
}
pub fn native_parity_embed_supported(t: i32) -> bool {
    native_parity_iq_supported(t) || t == 30
}
pub fn native_parity_row_bytes(t: i32, n: usize) -> usize {
    match t {
        16 => n / 256 * 66,
        17 => n / 256 * 74,
        18 => n / 256 * 98,
        20 => n / 32 * 18,
        21 => n / 256 * 110,
        22 => n / 256 * 82,
        29 => n / 256 * 56,
        23 => n / 256 * 136,
        11 => n / 256 * 110,
        42 => n / 64 * 18,
        12 => n / 256 * 144,
        13 => n / 256 * 176,
        7 => n / 32 * 24,
        8 => n / 32 * 34,
        30 => n * 2,
        _ => 0,
    }
}
pub(super) fn split(t: i32) -> bool {
    matches!(t, 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42)
}
pub(super) fn layout(gu: i32, down: i32) -> BenchResult<Layout> {
    if !matches!(gu, 16 | 17 | 18 | 21 | 22 | 23 | 29 | 42 | 12 | 13 | 8)
        || !matches!(down, 20 | 23 | 42 | 7 | 8)
    {
        return Err("Original grouped format unsupported".into());
    }
    let g = native_parity_row_bytes(gu, H);
    let d = native_parity_row_bytes(down, FF);
    let up = FF * g;
    let off = up * 2;
    Ok(Layout {
        gu,
        down,
        h: H as i64,
        ff: FF as i64,
        gu_row: g as u64,
        down_row: d as u64,
        up: up as u64,
        d: off as u64,
        bytes: (off + H * d) as u64,
    })
}
pub(super) fn command(
    name: &'static str,
    grid: [u32; 3],
    block: [u32; 3],
    args: Vec<Arg>,
) -> BenchResult<Command> {
    message(Command::new(name, grid, block, args))
}
pub(super) fn address(b: &DeviceBuffer<'_>, offset: usize, bytes: usize) -> BenchResult<u64> {
    let h = b
        .handle
        .ok_or_else(|| "parity buffer released".to_string())?;
    message(h.checked_subspan(b.len(), offset, bytes)).map(|h| h.qwen_address())
}
pub(super) fn bytes_f32(v: &[f32]) -> BenchResult<Vec<u8>> {
    let n = v.len().checked_mul(4).ok_or("input extent overflow")?;
    let mut b = Vec::new();
    b.try_reserve_exact(n).map_err(|_| "input allocation")?;
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}
pub(super) fn bytes_i32(v: &[i32]) -> BenchResult<Vec<u8>> {
    let mut b = Vec::new();
    b.try_reserve_exact(v.len() * 4)
        .map_err(|_| "token allocation")?;
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}
pub(super) fn floats(v: Vec<u8>) -> BenchResult<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(v.len() / 4)
        .map_err(|_| "F32 readback allocation")?;
    for x in v.chunks_exact(4) {
        out.push(f32::from_le_bytes(
            x.try_into().map_err(|_| "F32 readback extent")?,
        ));
    }
    Ok(out)
}
