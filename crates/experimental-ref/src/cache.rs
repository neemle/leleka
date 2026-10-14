//! CPU twin of the experimental KV programs' *data movement*: paged pools with the Original's row layout,
//! the append kernels (`kv_append_q4_*`, `kv_append_q8_*`) and the gathers (`kv_gather_q4_*`,
//! `kv_gather_q8_*`) of `kv_q4.cu` / `kv_q8.cu`, including the KV-streaming write rule (the host copy always,
//! the VRAM page only when the block is resident, i.e. `table[block] >= 0`) and the K8V4 / V-only call
//! compositions of `layer.cpp`.
//!
//! The pools are plain byte vectors in exactly the device layout, so a pool dumped from a (emulated or real)
//! kernel run compares byte-for-byte. Nothing here is a performance model.

use crate::f16::f16_from_f32;
use crate::kv_q8::{self, KV_Q8_GROUP};
use crate::layout::{KvFormat, QsaShapes, physical_row};
use crate::q4_0::{self, BLOCK_BYTES, Contraction, QK4_0};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// fp16 pools are not part of the experimental programs.
    UnsupportedFormat,
    /// `head_dim` must be 256 for the Hadamard formats and a multiple of 64 for INT8.
    Geometry,
    /// A cell position or selection id is outside the page table.
    OutOfRange,
}

/// One bundle of pool arrays (a VRAM pool, a streaming host copy or a prompt staging pool).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolSet {
    pub k_q: Vec<u8>,
    pub v_q: Vec<u8>,
    pub k_scale: Vec<u8>,
    pub v_scale: Vec<u8>,
    pub k_q4: Vec<u8>,
    pub v_q4: Vec<u8>,
}

impl PoolSet {
    /// A pool array by the names of `layout::pool_arrays` / `layout::stream_runs`.
    pub fn array(&self, name: &str) -> Option<&Vec<u8>> {
        Some(match name {
            "k_q" => &self.k_q,
            "v_q" => &self.v_q,
            "k_scale" => &self.k_scale,
            "v_scale" => &self.v_scale,
            "k_q4" => &self.k_q4,
            "v_q4" => &self.v_q4,
            _ => return None,
        })
    }
    pub fn array_mut(&mut self, name: &str) -> Option<&mut Vec<u8>> {
        Some(match name {
            "k_q" => &mut self.k_q,
            "v_q" => &mut self.v_q,
            "k_scale" => &mut self.k_scale,
            "v_scale" => &mut self.v_scale,
            "k_q4" => &mut self.k_q4,
            "v_q4" => &mut self.v_q4,
            _ => return None,
        })
    }

    /// Zeroed pools of `rows` physical rows for `format` (rows = pages x n_head_kv x page_size).
    pub fn new(format: KvFormat, shapes: &QsaShapes, rows: u64) -> Result<Self, CacheError> {
        let hd = shapes.head_dim as u64;
        if format == KvFormat::Fp16 {
            return Err(CacheError::UnsupportedFormat);
        }
        let q4 = (rows * q4_0::bytes_per_head(hd as usize)) as usize;
        let codes = (rows * hd) as usize;
        let scales = (rows * (hd / KV_Q8_GROUP as u64) * 2) as usize;
        let mut p = Self::default();
        match format {
            KvFormat::Q4_0 => {
                p.k_q4 = vec![0; q4];
                p.v_q4 = vec![0; q4];
            }
            KvFormat::K8V4 => {
                p.k_q = vec![0; codes];
                p.k_scale = vec![0; scales];
                p.v_q4 = vec![0; q4];
            }
            KvFormat::Int8 | KvFormat::Int8Rotated => {
                p.k_q = vec![0; codes];
                p.v_q = vec![0; codes];
                p.k_scale = vec![0; scales];
                p.v_scale = vec![0; scales];
            }
            KvFormat::Int8Keyless => {
                p.v_q = vec![0; codes];
                p.v_scale = vec![0; scales];
            }
            KvFormat::Fp16 => unreachable!(),
        }
        Ok(p)
    }
}

fn check_geometry(format: KvFormat, s: &QsaShapes) -> Result<(), CacheError> {
    let hd = s.head_dim;
    let ok = match format {
        KvFormat::Q4_0 | KvFormat::K8V4 => hd == 256,
        KvFormat::Fp16 => false,
        _ => hd > 0 && hd % KV_Q8_GROUP as i64 == 0,
    };
    if ok && s.n_head_kv > 0 && s.page_size > 0 { Ok(()) } else { Err(CacheError::Geometry) }
}

fn write_q4(pool: &mut [u8], row: u64, b: usize, blk: &q4_0::BlockQ4_0, blocks_per_head: usize) {
    let at = (row as usize * blocks_per_head + b) * BLOCK_BYTES;
    pool[at..at + BLOCK_BYTES].copy_from_slice(&blk.to_bytes());
}

fn write_q8(codes: &mut [u8], scales: &mut [u8], row: u64, g: usize, group: &[i8; KV_Q8_GROUP], sbits: u16, hd: usize) {
    let at = row as usize * hd + g * KV_Q8_GROUP;
    for (i, c) in group.iter().enumerate() {
        codes[at + i] = *c as u8;
    }
    let sat = (row as usize * (hd / KV_Q8_GROUP) + g) * 2;
    scales[sat..sat + 2].copy_from_slice(&sbits.to_le_bytes());
}

/// Which half a Q4_0 / INT8 append writes (the Original launches z = 0 for K and z = 1 for V; the K8V4 and
/// V-only compositions fold the unused half onto the used pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    K,
    V,
}

/// `kv_append_q4_kernel` for one cell and one half: `x` is `[n_head_kv][head_dim]`, already rotated.
#[allow(clippy::too_many_arguments)]
pub fn append_q4_half(
    pool: &mut [u8],
    host: Option<&mut [u8]>,
    table: &[i32],
    pos: i64,
    x: &[f32],
    s: &QsaShapes,
    c: Contraction,
) -> Result<(), CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    if hd != 256 || x.len() != kvh as usize * hd {
        return Err(CacheError::Geometry);
    }
    let blk_page = (pos / ps) as usize;
    let page = *table.get(blk_page).ok_or(CacheError::OutOfRange)?;
    let slot = (pos % ps) as u64;
    let bph = hd / QK4_0;
    let mut host = host;
    for h in 0..kvh {
        for b in 0..bph {
            let g: &[f32; 32] = x[h as usize * hd + b * QK4_0..][..QK4_0].try_into().expect("group");
            let blk = q4_0::quantize_group(g, c);
            if page >= 0 {
                write_q4(pool, physical_row(s, page as u64, h, slot), b, &blk, bph);
            }
            if let Some(hp) = host.as_deref_mut() {
                write_q4(hp, physical_row(s, blk_page as u64, h, slot), b, &blk, bph);
            }
        }
    }
    Ok(())
}

/// `kv_append_q8_kernel` for one cell and one half. `k_q`/`k_scale` of a value-only cache are simply never
/// passed (the Original passes null pointers and launches z = 1 only).
#[allow(clippy::too_many_arguments)]
pub fn append_q8_half(
    codes: &mut [u8],
    scales: &mut [u8],
    host: Option<(&mut [u8], &mut [u8])>,
    table: &[i32],
    pos: i64,
    x: &[f32],
    s: &QsaShapes,
) -> Result<(), CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    if hd % KV_Q8_GROUP != 0 || x.len() != kvh as usize * hd {
        return Err(CacheError::Geometry);
    }
    let blk_page = (pos / ps) as usize;
    let page = *table.get(blk_page).ok_or(CacheError::OutOfRange)?;
    let slot = (pos % ps) as u64;
    let mut host = host;
    for h in 0..kvh {
        for g in 0..hd / KV_Q8_GROUP {
            let grp: &[f32; KV_Q8_GROUP] =
                x[h as usize * hd + g * KV_Q8_GROUP..][..KV_Q8_GROUP].try_into().expect("group");
            let (q, sbits) = kv_q8::quantize_group(grp);
            if page >= 0 {
                write_q8(codes, scales, physical_row(s, page as u64, h, slot), g, &q, sbits, hd);
            }
            if let Some((hc, hs)) = host.as_mut() {
                write_q8(hc, hs, physical_row(s, blk_page as u64, h, slot), g, &q, sbits, hd);
            }
        }
    }
    Ok(())
}

/// The whole cell append of `layer.cpp` for `format`: rotation is the caller's (`fwht256` of K and/or V as
/// [`KvFormat::rotates_k`] / [`KvFormat::rotates_v`] say); this writes the already-rotated `k` and `v`.
/// K8V4 is the composed call (INT8 K, Q4_0 V); a value-only cache ignores `k`.
#[allow(clippy::too_many_arguments)]
pub fn append_cell(
    format: KvFormat,
    pools: &mut PoolSet,
    mut host: Option<&mut PoolSet>,
    table: &[i32],
    pos: i64,
    k: &[f32],
    v: &[f32],
    s: &QsaShapes,
    c: Contraction,
) -> Result<(), CacheError> {
    check_geometry(format, s)?;
    match format {
        KvFormat::Q4_0 => {
            append_q4_half(&mut pools.k_q4, host.as_deref_mut().map(|h| &mut h.k_q4[..]), table, pos, k, s, c)?;
            append_q4_half(&mut pools.v_q4, host.as_deref_mut().map(|h| &mut h.v_q4[..]), table, pos, v, s, c)
        }
        KvFormat::Int8 | KvFormat::Int8Rotated => {
            let h = host.as_deref_mut();
            let (hk, hv) = match h {
                Some(h) => {
                    let PoolSet { k_q, v_q, k_scale, v_scale, .. } = h;
                    (Some((&mut k_q[..], &mut k_scale[..])), Some((&mut v_q[..], &mut v_scale[..])))
                }
                None => (None, None),
            };
            append_q8_half(&mut pools.k_q, &mut pools.k_scale, hk, table, pos, k, s)?;
            append_q8_half(&mut pools.v_q, &mut pools.v_scale, hv, table, pos, v, s)
        }
        KvFormat::Int8Keyless => {
            let hv = host.as_deref_mut().map(|h| (&mut h.v_q[..], &mut h.v_scale[..]));
            append_q8_half(&mut pools.v_q, &mut pools.v_scale, hv, table, pos, v, s)
        }
        KvFormat::K8V4 => {
            // layer.cpp: fwht256(vcur); kv_append_q8_step(k_q, k_q, ..., kcur, kcur); kv_append_q4_step(v_q4, v_q4, ..., vcur, vcur)
            // mode 0 only: no host mirror ("K8V4 does not support streaming")
            append_q8_half(&mut pools.k_q, &mut pools.k_scale, None, table, pos, k, s)?;
            append_q4_half(&mut pools.v_q4, None, table, pos, v, s, c)
        }
        KvFormat::Fp16 => Err(CacheError::UnsupportedFormat),
    }
}

/// `kv_gather_q4_kernel`: for each selected cell, head and element, `fp16(code * d)` (rotated domain), as
/// `[id][head][head_dim]` fp16 bits.
pub fn gather_q4(pool: &[u8], table: &[i32], ids: &[i32], s: &QsaShapes) -> Result<Vec<u16>, CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    let bph = hd / QK4_0;
    let mut out = vec![0u16; ids.len() * kvh as usize * hd];
    for (i, &cell) in ids.iter().enumerate() {
        let page = *table.get((cell as i64 / ps) as usize).ok_or(CacheError::OutOfRange)?;
        for h in 0..kvh {
            let row = physical_row(s, page as u64, h, (cell as i64 % ps) as u64);
            for b in 0..bph {
                let at = (row as usize * bph + b) * BLOCK_BYTES;
                let blk = q4_0::BlockQ4_0::from_bytes(&pool[at..at + BLOCK_BYTES]);
                for t in 0..QK4_0 {
                    out[(i * kvh as usize + h as usize) * hd + b * QK4_0 + t] = blk.gather_bits(t);
                }
            }
        }
    }
    Ok(out)
}

/// `kv_gather_q8_kernel` for one half.
pub fn gather_q8(codes: &[u8], scales: &[u8], table: &[i32], ids: &[i32], s: &QsaShapes) -> Result<Vec<u16>, CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    let groups = hd / KV_Q8_GROUP;
    let mut out = vec![0u16; ids.len() * kvh as usize * hd];
    for (i, &cell) in ids.iter().enumerate() {
        let page = *table.get((cell as i64 / ps) as usize).ok_or(CacheError::OutOfRange)?;
        for h in 0..kvh {
            let row = physical_row(s, page as u64, h, (cell as i64 % ps) as u64) as usize;
            for d in 0..hd {
                let sat = (row * groups + d / KV_Q8_GROUP) * 2;
                let sbits = u16::from_le_bytes([scales[sat], scales[sat + 1]]);
                out[(i * kvh as usize + h as usize) * hd + d] = kv_q8::gather_bits(codes[row * hd + d] as i8, sbits);
            }
        }
    }
    Ok(out)
}

/// The dequantized values the fused attention reads (`load8_*`), `[id][head][head_dim]` f32, unrounded.
pub fn dequant_q4(pool: &[u8], table: &[i32], ids: &[i32], s: &QsaShapes) -> Result<Vec<f32>, CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    let bph = hd / QK4_0;
    let mut out = vec![0f32; ids.len() * kvh as usize * hd];
    for (i, &cell) in ids.iter().enumerate() {
        let page = *table.get((cell as i64 / ps) as usize).ok_or(CacheError::OutOfRange)?;
        for h in 0..kvh {
            let row = physical_row(s, page as u64, h, (cell as i64 % ps) as u64);
            for b in 0..bph {
                let at = (row as usize * bph + b) * BLOCK_BYTES;
                let blk = q4_0::BlockQ4_0::from_bytes(&pool[at..at + BLOCK_BYTES]);
                for t in 0..QK4_0 {
                    out[(i * kvh as usize + h as usize) * hd + b * QK4_0 + t] = blk.dequant(t);
                }
            }
        }
    }
    Ok(out)
}

pub fn dequant_q8(codes: &[u8], scales: &[u8], table: &[i32], ids: &[i32], s: &QsaShapes) -> Result<Vec<f32>, CacheError> {
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    let groups = hd / KV_Q8_GROUP;
    let mut out = vec![0f32; ids.len() * kvh as usize * hd];
    for (i, &cell) in ids.iter().enumerate() {
        let page = *table.get((cell as i64 / ps) as usize).ok_or(CacheError::OutOfRange)?;
        for h in 0..kvh {
            let row = physical_row(s, page as u64, h, (cell as i64 % ps) as u64) as usize;
            for d in 0..hd {
                let sat = (row * groups + d / KV_Q8_GROUP) * 2;
                let sbits = u16::from_le_bytes([scales[sat], scales[sat + 1]]);
                out[(i * kvh as usize + h as usize) * hd + d] = kv_q8::dequant(codes[row * hd + d] as i8, sbits);
            }
        }
    }
    Ok(out)
}

/// fp16 bits of a float, for fixtures that compare rounded scratch.
pub fn half_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f16_from_f32(*x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fwht;

    const S: QsaShapes = QsaShapes::real();

    fn cell(seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..512)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    fn identity_table(pages: usize) -> Vec<i32> {
        (0..pages as i32).collect()
    }

    #[test]
    fn q4_round_trip_stays_within_half_a_step_in_the_rotated_domain() {
        let pages = 4;
        let rows = pages as u64 * S.rows_per_page();
        let mut pools = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
        let table = identity_table(pages);
        let mut k = cell(1, 4.0);
        let mut v = cell(2, 4.0);
        fwht::fwht256_rows_in_place(&mut k);
        fwht::fwht256_rows_in_place(&mut v);
        append_cell(KvFormat::Q4_0, &mut pools, None, &table, 5, &k, &v, &S, Contraction::Separate).unwrap();
        let back = dequant_q4(&pools.k_q4, &table, &[5], &S).unwrap();
        for (i, (a, b)) in back.iter().zip(&k).enumerate() {
            let blk = i / 32;
            let amax = k[blk * 32..blk * 32 + 32].iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!((a - b).abs() <= amax / 8.0 * 1.01 + 1e-6, "{i}: {a} {b}");
        }
        // nothing else was written
        let gather = gather_q4(&pools.k_q4, &table, &[5], &S).unwrap();
        assert_eq!(gather.len(), 512);
        let zero_cell = dequant_q4(&pools.k_q4, &table, &[0], &S).unwrap();
        assert!(zero_cell.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn streaming_write_rule_host_always_vram_only_when_resident() {
        let pages = 4;
        let rows = pages as u64 * S.rows_per_page();
        let mut pools = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
        let mut host = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
        let table = vec![-1, 0, -1, 1]; // blocks 0 and 2 not resident
        let k = cell(3, 2.0);
        let v = cell(4, 2.0);
        for pos in 0..16 {
            append_cell(KvFormat::Int8, &mut pools, Some(&mut host), &table, pos, &k, &v, &S, Contraction::Fused).unwrap();
        }
        assert!(host.k_q.iter().any(|b| *b != 0));
        // resident slots (pages 0 and 1 of the VRAM pool) hold blocks 1 and 3, the rest is untouched
        let row_bytes = 256;
        let slot_rows = |p: usize| (p as u64 * S.rows_per_page()) as usize * row_bytes;
        let per_page = S.rows_per_page() as usize * row_bytes;
        assert_eq!(pools.k_q[slot_rows(0)..slot_rows(0) + per_page], host.k_q[slot_rows(1)..slot_rows(1) + per_page]);
        assert_eq!(pools.k_q[slot_rows(1)..slot_rows(1) + per_page], host.k_q[slot_rows(3)..slot_rows(3) + per_page]);
        assert!(pools.k_q[slot_rows(2)..].iter().all(|b| *b == 0));
    }

    #[test]
    fn k8v4_composition_writes_int8_k_and_q4_v_only() {
        let rows = 2 * S.rows_per_page();
        let mut pools = PoolSet::new(KvFormat::K8V4, &S, rows).unwrap();
        let table = identity_table(2);
        let k = cell(5, 3.0);
        let mut v = cell(6, 3.0);
        fwht::fwht256_rows_in_place(&mut v);
        append_cell(KvFormat::K8V4, &mut pools, None, &table, 0, &k, &v, &S, Contraction::Fused).unwrap();
        assert!(pools.k_q.iter().any(|b| *b != 0) && pools.v_q4.iter().any(|b| *b != 0));
        assert!(pools.v_q.is_empty() && pools.k_q4.is_empty());
        let kd = dequant_q8(&pools.k_q, &pools.k_scale, &table, &[0], &S).unwrap();
        for (a, b) in kd.iter().zip(&k) {
            assert!((a - b).abs() < 0.05, "{a} {b}");
        }
    }

    #[test]
    fn fp16_is_refused_and_geometry_is_checked() {
        assert_eq!(PoolSet::new(KvFormat::Fp16, &S, 4), Err(CacheError::UnsupportedFormat));
        let mut bad = S;
        bad.head_dim = 128;
        let mut p = PoolSet::new(KvFormat::Q4_0, &S, 8).unwrap();
        assert_eq!(
            append_cell(KvFormat::Q4_0, &mut p, None, &[0, 1], 0, &[0.0; 256], &[0.0; 256], &bad, Contraction::Fused),
            Err(CacheError::Geometry)
        );
    }
}
