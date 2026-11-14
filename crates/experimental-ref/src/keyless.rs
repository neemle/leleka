//! Keyless / V-only QSA (`STRATA_KEYLESS_ROUTING`, charter G7, `docs/keyless-runtime.md`): the routing-matrix
//! artifact (`SKLROUT1`, `src/core/keyless.cpp`), the in-place query routing kernel (`keyless.cu`) and the
//! positional key reconstruction the V-only attention performs (`attn_chunk_kernel<4>`).
//!
//! The cache stores only INT8 V (codes + one fp16 scale per 64 values; 528 B per cell and layer). The query is
//! routed by an explicit per-head 256x256 matrix, then position-encoded; scores are taken against RoPE(V) at
//! each cell's position and the value sum retrieves the raw, unrotated V.
//!
//! EXPERIMENTAL with a FAILED model-quality gate (`docs/experiments/2026-10-04-keyless-runtime.md`): off by
//! default, never silently enabled; initial support requires INT8, no Hadamard rotation, one GPU stage and zero
//! position base.

use std::collections::BTreeSet;

pub const MAGIC: &[u8; 8] = b"SKLROUT1";
pub const VERSION: u32 = 1;
pub const DIM: usize = 256;
/// Rotated dimensions of the V-only keys (`keyless_n_rot`, the kernel requires exactly 64).
pub const N_ROT: usize = 64;

/// `__ldg`-free `mrope_pos`: with a `[cell][3]` (t, h, w) table the pair rotates by `tab[cell * 3 + pair % 3]`,
/// without one the position is the cell index (`mrope.hpp`).
pub fn mrope_pos(tab: Option<&[i32]>, pos: i32, pair: i32) -> i32 {
    tab.map_or(pos, |t| t[pos as usize * 3 + (pair % 3) as usize])
}

/// `route_kernel`, host twin: `tokens x heads` queries of 256 floats are replaced by `matrix[head] * q`,
/// `sum = fmaf(row[i], weight[i], sum)` over i = 0..255 in order, where row `d` of head `h`'s matrix is
/// `matrices[(h * 256 + d) * 256 ..]` ("output-major"). Block `b = token * heads + head` reads head `b % heads`.
pub fn route_query(q: &mut [f32], matrices: &[f32], tokens: usize, heads: usize) -> Result<(), KeylessError> {
    if q.len() != tokens * heads * DIM || matrices.len() != heads * DIM * DIM || tokens < 1 || heads < 1 {
        return Err(KeylessError::Geometry);
    }
    if tokens > i32::MAX as usize / heads {
        return Err(KeylessError::Geometry);
    }
    for block in 0..tokens * heads {
        let h = block % heads;
        let query = &mut q[block * DIM..(block + 1) * DIM];
        let row: [f32; DIM] = (*query).try_into().expect("row");
        for d in 0..DIM {
            let weight = &matrices[(h * DIM + d) * DIM..][..DIM];
            let mut sum = 0.0f32;
            for i in 0..DIM {
                sum = row[i].mul_add(weight[i], sum);
            }
            query[d] = sum;
        }
    }
    Ok(())
}

/// Launch-argument admission of `keyless_route_query` (the host wrapper's check).
pub fn check_route_geometry(tokens: i64, heads: i64, dim: i64) -> Result<(), KeylessError> {
    if tokens < 1 || heads < 1 || dim != DIM as i64 || tokens > i64::from(i32::MAX) / heads {
        return Err(KeylessError::Geometry);
    }
    Ok(())
}

/// The key of a V-only cell: RoPE applied to the first 64 dimensions of the dequantized V row (`v` is 256
/// values), pairs `(d, d +- 32)`; `cos`/`sin` are `[position][32]` tables (`build_rope_table`).
pub fn key_from_value(v: &[f32], cell: i32, cos: &[f32], sin: &[f32], mrope: Option<&[i32]>) -> Vec<f32> {
    assert_eq!(v.len(), DIM);
    let half = N_ROT / 2;
    let mut k = v.to_vec();
    for d in 0..N_ROT {
        let pair = d % half;
        let rotary_pos = mrope_pos(mrope, cell, pair as i32) as usize;
        let co = cos[rotary_pos * half + pair];
        let si = sin[rotary_pos * half + pair];
        let other = if d < half { d + half } else { d - half };
        k[d] = if d < half { v[d] * co - v[other] * si } else { v[d] * co + v[other] * si };
    }
    k
}

// -------------------------------------------------------------------------------------------- artifact

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeylessError {
    Geometry,
    /// Header, version or geometry differs from the model (`invalid keyless artifact header/geometry`).
    Header,
    Truncated,
    /// A layer id is out of range, not a QSA layer, or repeated.
    InvalidLayer(u32),
    /// A source projection is missing or its type, size or encoding differs.
    SourceMismatch {
        layer: u32,
        role: &'static str,
    },
    /// The FNV-1a 64 of the source projection bytes differs from the artifact's record.
    Fingerprint {
        layer: u32,
        role: &'static str,
    },
    NonFinite(u32),
    Trailing,
}

impl std::fmt::Display for KeylessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Geometry => f.write_str("invalid keyless query routing geometry or artifact"),
            Self::Header => f.write_str("invalid keyless artifact header/geometry"),
            Self::Truncated => f.write_str("truncated keyless artifact"),
            Self::InvalidLayer(l) => write!(f, "keyless artifact has invalid/duplicate layer {l}"),
            Self::SourceMismatch { layer, role } => {
                write!(f, "keyless artifact source projection geometry/type mismatch (layer {layer}, {role})")
            }
            Self::Fingerprint { layer, role } => {
                write!(f, "keyless artifact source projection fingerprint mismatch (layer {layer}, {role})")
            }
            Self::NonFinite(l) => write!(f, "truncated/nonfinite keyless query matrix (layer {l})"),
            Self::Trailing => f.write_str("keyless artifact has trailing data"),
        }
    }
}
impl std::error::Error for KeylessError {}

/// The model's side of the admission: `ModelGeometry` and its QSA layer set.
#[derive(Clone, Debug)]
pub struct KeylessGeometry {
    pub n_layers: u32,
    pub qsa_layers: BTreeSet<u32>,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub n_embd: u32,
}

impl KeylessGeometry {
    /// `layer % 4 == 3` is a QSA layer (`is_qsa_layer`).
    pub fn real() -> Self {
        Self {
            n_layers: 48,
            qsa_layers: (0..48).filter(|l| l % 4 == 3).collect(),
            n_head: 24,
            n_head_kv: 2,
            head_dim: 256,
            n_embd: 2560,
        }
    }
}

/// One source projection of the loaded model (`WeightTable::find("blk.<l>.attn_<role>.weight")`).
#[derive(Clone, Copy, Debug)]
pub struct SourceTensor<'a> {
    pub native_type: i32,
    pub elements: u64,
    /// The native (quantized) bytes; at least the artifact's recorded length.
    pub data: &'a [u8],
}

#[derive(Clone, Debug, PartialEq)]
pub struct RoutingLayer {
    pub layer: u32,
    /// `[heads][256][256]` output-major matrices.
    pub matrices: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Routing {
    pub layers: Vec<RoutingLayer>,
}

impl Routing {
    /// `keyless_routing(layer)`.
    pub fn layer(&self, layer: u32) -> Option<&[f32]> {
        self.layers.iter().find(|l| l.layer == layer).map(|l| &l.matrices[..])
    }
}

/// FNV-1a 64 (the artifact's fingerprint of the source bytes).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `(block_elements, block_bytes)` of the native projection encodings the artifact records
/// (`kind`: 42 Q2_0, 8 Q8_0, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS).
pub fn block_geometry(kind: u32) -> Option<(u64, u64)> {
    let elements = match kind {
        42 => 64,
        8 => 32,
        _ => 256,
    };
    let bytes = match kind {
        42 => 18,
        11 => 110,
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        8 => 34,
        _ => return None,
    };
    Some((elements, bytes))
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], KeylessError> {
        let end = self.at.checked_add(n).ok_or(KeylessError::Truncated)?;
        let s = self.b.get(self.at..end).ok_or(KeylessError::Truncated)?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, KeylessError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    fn u64(&mut self) -> Result<u64, KeylessError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }
}

/// Whether the header fields name this model: version, layer count, heads and head dimension.
fn header_matches(g: &KeylessGeometry, (version, layers, heads, dim): (u32, u32, u32, u32)) -> bool {
    version == VERSION
        && layers as usize == g.qsa_layers.len()
        && heads == g.n_head
        && dim == g.head_dim
        && dim as usize == DIM
}

/// The magic and header of an artifact checked against the model: (layer count, head count).
fn read_artifact_header(r: &mut Reader<'_>, g: &KeylessGeometry) -> Result<(u32, u32), KeylessError> {
    let magic = r.take(8)?;
    if magic != MAGIC {
        return Err(KeylessError::Header);
    }
    let fields = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
    if !header_matches(g, fields) {
        return Err(KeylessError::Header);
    }
    Ok((fields.1, fields.2))
}

/// The elements the source projection of `role` must have.
fn expected_elements(g: &KeylessGeometry, role: &str) -> u64 {
    let heads = if role == "q" { u64::from(g.n_head) * 2 } else { u64::from(g.n_head_kv) };
    u64::from(g.n_embd) * u64::from(g.head_dim) * heads
}

/// The source bytes an artifact entry covers, when the entry matches the source projection.
fn covered_source<'a>(w: &SourceTensor<'a>, kind: u32, nbytes: u64, expected_elements: u64) -> Option<&'a [u8]> {
    if w.native_type as i64 != i64::from(kind)
        || nbytes == 0
        || nbytes > expected_elements * 4
        || expected_elements != w.elements
    {
        return None;
    }
    let (block_elements, block_bytes) = block_geometry(kind)?;
    if !expected_elements.is_multiple_of(block_elements) || nbytes != expected_elements / block_elements * block_bytes {
        return None;
    }
    w.data.get(..nbytes as usize)
}

/// One role entry of a layer: its recorded type, length and fingerprint against the model's source projection.
fn check_role<'a, F: Fn(u32, &str) -> Option<SourceTensor<'a>> + ?Sized>(
    r: &mut Reader<'_>,
    g: &KeylessGeometry,
    source: &F,
    (layer, role): (u32, &'static str),
) -> Result<(), KeylessError> {
    let kind = r.u32()?;
    let nbytes = r.u64()?;
    let wanted = r.u64()?;
    let mismatch = KeylessError::SourceMismatch { layer, role };
    let w = source(layer, role).ok_or_else(|| mismatch.clone())?;
    let data = covered_source(&w, kind, nbytes, expected_elements(g, role)).ok_or(mismatch)?;
    if fnv1a64(data) != wanted {
        return Err(KeylessError::Fingerprint { layer, role });
    }
    Ok(())
}

/// A layer's routing matrices (`heads` of 256 x 256 floats), all finite.
fn read_matrices(r: &mut Reader<'_>, layer: u32, heads: u32) -> Result<Vec<f32>, KeylessError> {
    let n = heads as usize * DIM * DIM;
    let raw = r.take(n * 4)?;
    let matrices: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4"))).collect();
    if matrices.iter().any(|v| !v.is_finite()) {
        return Err(KeylessError::NonFinite(layer));
    }
    Ok(matrices)
}

/// The next layer id, which must be a layer with quantized-score attention that was not seen before.
fn admit_layer(r: &mut Reader<'_>, g: &KeylessGeometry, seen: &mut BTreeSet<u32>) -> Result<u32, KeylessError> {
    let layer = r.u32()?;
    if layer >= g.n_layers || !g.qsa_layers.contains(&layer) || !seen.insert(layer) {
        return Err(KeylessError::InvalidLayer(layer));
    }
    Ok(layer)
}

/// `keyless_load` minus the CUDA allocations: parse and fully admit a `SKLROUT1` artifact against the model's
/// geometry and its source projections. Every check happens before any matrix would reach a device.
pub fn parse_artifact<'a>(
    bytes: &[u8],
    g: &KeylessGeometry,
    source: &(impl Fn(u32, &str) -> Option<SourceTensor<'a>> + ?Sized),
) -> Result<Routing, KeylessError> {
    let mut r = Reader { b: bytes, at: 0 };
    let (layers, heads) = read_artifact_header(&mut r, g)?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for _ in 0..layers {
        let layer = admit_layer(&mut r, g, &mut seen)?;
        for role in ["q", "k", "v"] {
            check_role(&mut r, g, source, (layer, role))?;
        }
        out.push(RoutingLayer { layer, matrices: read_matrices(&mut r, layer, heads)? });
    }
    if r.at != bytes.len() {
        return Err(KeylessError::Trailing);
    }
    Ok(Routing { layers: out })
}

#[cfg(test)]
mod tests;
