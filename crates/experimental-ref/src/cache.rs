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
        Ok(Self::zeroed(format, (q4, codes, scales)))
    }

    /// The pools `format` uses, zeroed: Q4_0 pool, INT8 code and scale byte counts.
    fn zeroed(format: KvFormat, (q4, codes, scales): (usize, usize, usize)) -> Self {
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
        p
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

/// The INT8 code and scale arrays of one half, with the `head_dim` that strides their rows.
pub struct Q8Slabs<'a> {
    codes: &'a mut [u8],
    scales: &'a mut [u8],
    head_dim: usize,
}

impl<'a> Q8Slabs<'a> {
    /// The code and scale arrays of one half, strided by the head dimension of `s`.
    pub fn new(codes: &'a mut [u8], scales: &'a mut [u8], s: &QsaShapes) -> Self {
        Self { codes, scales, head_dim: s.head_dim as usize }
    }

    fn write(&mut self, row: u64, g: usize, group: &[i8; KV_Q8_GROUP], sbits: u16) {
        let hd = self.head_dim;
        let at = row as usize * hd + g * KV_Q8_GROUP;
        for (i, c) in group.iter().enumerate() {
            self.codes[at + i] = *c as u8;
        }
        let sat = (row as usize * (hd / KV_Q8_GROUP) + g) * 2;
        self.scales[sat..sat + 2].copy_from_slice(&sbits.to_le_bytes());
    }
}

/// Where one cell append lands: the page table, the cell position and the pool geometry.
#[derive(Clone, Copy)]
pub struct CellAt<'a> {
    pub page_table: &'a [i32],
    pub position: i64,
    pub shapes: &'a QsaShapes,
}

/// The already-rotated K and V rows of one cell.
#[derive(Clone, Copy)]
pub struct CellKv<'a> {
    pub k: &'a [f32],
    pub v: &'a [f32],
}

/// A pool bundle and its streaming host mirror (`None` when the cache is not streaming).
pub struct PoolTarget<'a> {
    pub pools: &'a mut PoolSet,
    pub host: Option<&'a mut PoolSet>,
}

/// Which half a Q4_0 / INT8 append writes (the Original launches z = 0 for K and z = 1 for V; the K8V4 and
/// V-only compositions fold the unused half onto the used pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    K,
    V,
}

/// The block (page-table index), the physical page it maps to (negative: not resident) and the slot within the
/// page of cell `pos`.
fn cell_target(table: &[i32], pos: i64, page_size: i64) -> Result<(usize, i32, u64), CacheError> {
    let blk_page = (pos / page_size) as usize;
    let page = *table.get(blk_page).ok_or(CacheError::OutOfRange)?;
    Ok((blk_page, page, (pos % page_size) as u64))
}

/// `kv_append_q4_kernel` for one cell and one half: `x` is `[n_head_kv][head_dim]`, already rotated.
pub fn append_q4_half(
    pool: &mut [u8],
    host: Option<&mut [u8]>,
    at: CellAt,
    x: &[f32],
    c: Contraction,
) -> Result<(), CacheError> {
    let CellAt { page_table: table, position: pos, shapes: s } = at;
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    if hd != 256 || x.len() != kvh as usize * hd {
        return Err(CacheError::Geometry);
    }
    let (blk_page, page, slot) = cell_target(table, pos, ps)?;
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
pub fn append_q8_half(mut slabs: Q8Slabs, host: Option<Q8Slabs>, at: CellAt, x: &[f32]) -> Result<(), CacheError> {
    let CellAt { page_table: table, position: pos, shapes: s } = at;
    let (hd, kvh, ps) = (s.head_dim as usize, s.n_head_kv as u64, s.page_size);
    if hd % KV_Q8_GROUP != 0 || x.len() != kvh as usize * hd {
        return Err(CacheError::Geometry);
    }
    let (blk_page, page, slot) = cell_target(table, pos, ps)?;
    let mut host = host;
    for h in 0..kvh {
        for g in 0..hd / KV_Q8_GROUP {
            let grp: &[f32; KV_Q8_GROUP] =
                x[h as usize * hd + g * KV_Q8_GROUP..][..KV_Q8_GROUP].try_into().expect("group");
            let (q, sbits) = kv_q8::quantize_group(grp);
            if page >= 0 {
                slabs.write(physical_row(s, page as u64, h, slot), g, &q, sbits);
            }
            if let Some(hs) = host.as_mut() {
                hs.write(physical_row(s, blk_page as u64, h, slot), g, &q, sbits);
            }
        }
    }
    Ok(())
}

/// INT8 K and V of one cell, each with its own codes and scales (and the host mirror's, when streaming).
fn append_int8_pair(target: PoolTarget, at: CellAt, kv: CellKv) -> Result<(), CacheError> {
    let PoolTarget { pools, host } = target;
    let s = at.shapes;
    let (hk, hv) = match host {
        Some(PoolSet { k_q, v_q, k_scale, v_scale, .. }) => (
            Some(Q8Slabs::new(&mut k_q[..], &mut k_scale[..], s)),
            Some(Q8Slabs::new(&mut v_q[..], &mut v_scale[..], s)),
        ),
        None => (None, None),
    };
    append_q8_half(Q8Slabs::new(&mut pools.k_q, &mut pools.k_scale, s), hk, at, kv.k)?;
    append_q8_half(Q8Slabs::new(&mut pools.v_q, &mut pools.v_scale, s), hv, at, kv.v)
}

/// Q4_0 K and V of one cell, each into its own pool (and the host mirror's, when streaming).
fn append_q4_pair(target: PoolTarget, at: CellAt, kv: CellKv, c: Contraction) -> Result<(), CacheError> {
    let PoolTarget { pools, mut host } = target;
    append_q4_half(&mut pools.k_q4, host.as_deref_mut().map(|h| &mut h.k_q4[..]), at, kv.k, c)?;
    append_q4_half(&mut pools.v_q4, host.as_deref_mut().map(|h| &mut h.v_q4[..]), at, kv.v, c)
}

/// The whole cell append of `layer.cpp` for `format`: rotation is the caller's (`fwht256` of K and/or V as
/// [`KvFormat::rotates_k`] / [`KvFormat::rotates_v`] say); this writes the already-rotated `kv`.
/// K8V4 is the composed call (INT8 K, Q4_0 V); a value-only cache ignores `kv.k`.
pub fn append_cell(
    format: KvFormat,
    target: PoolTarget,
    at: CellAt,
    kv: CellKv,
    c: Contraction,
) -> Result<(), CacheError> {
    let s = at.shapes;
    check_geometry(format, s)?;
    let PoolTarget { pools, mut host } = target;
    match format {
        KvFormat::Q4_0 => append_q4_pair(PoolTarget { pools, host }, at, kv, c),
        KvFormat::Int8 | KvFormat::Int8Rotated => append_int8_pair(PoolTarget { pools, host }, at, kv),
        KvFormat::Int8Keyless => {
            let hv = host.as_deref_mut().map(|h| Q8Slabs::new(&mut h.v_q[..], &mut h.v_scale[..], s));
            append_q8_half(Q8Slabs::new(&mut pools.v_q, &mut pools.v_scale, s), hv, at, kv.v)
        }
        KvFormat::K8V4 => {
            // layer.cpp: fwht256(vcur); kv_append_q8_step(k_q, k_q, ..., kcur, kcur); kv_append_q4_step(v_q4, v_q4,
            // ..., vcur, vcur)
            // mode 0 only: no host mirror ("K8V4 does not support streaming")
            append_q8_half(Q8Slabs::new(&mut pools.k_q, &mut pools.k_scale, s), None, at, kv.k)?;
            append_q4_half(&mut pools.v_q4, None, at, kv.v, c)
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
pub fn gather_q8(
    codes: &[u8],
    scales: &[u8],
    table: &[i32],
    ids: &[i32],
    s: &QsaShapes,
) -> Result<Vec<u16>, CacheError> {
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

pub fn dequant_q8(
    codes: &[u8],
    scales: &[u8],
    table: &[i32],
    ids: &[i32],
    s: &QsaShapes,
) -> Result<Vec<f32>, CacheError> {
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
mod tests;
