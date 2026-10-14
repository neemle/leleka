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
    SourceMismatch { layer: u32, role: &'static str },
    /// The FNV-1a 64 of the source projection bytes differs from the artifact's record.
    Fingerprint { layer: u32, role: &'static str },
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

/// `keyless_load` minus the CUDA allocations: parse and fully admit a `SKLROUT1` artifact against the model's
/// geometry and its source projections. Every check happens before any matrix would reach a device.
pub fn parse_artifact<'a>(
    bytes: &[u8],
    g: &KeylessGeometry,
    source: &dyn Fn(u32, &str) -> Option<SourceTensor<'a>>,
) -> Result<Routing, KeylessError> {
    let mut r = Reader { b: bytes, at: 0 };
    let magic = r.take(8)?;
    if magic != MAGIC {
        return Err(KeylessError::Header);
    }
    let (version, layers, heads, dim) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
    if version != VERSION
        || layers as usize != g.qsa_layers.len()
        || heads != g.n_head
        || dim != g.head_dim
        || dim as usize != DIM
    {
        return Err(KeylessError::Header);
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for _ in 0..layers {
        let layer = r.u32()?;
        if layer >= g.n_layers || !g.qsa_layers.contains(&layer) || !seen.insert(layer) {
            return Err(KeylessError::InvalidLayer(layer));
        }
        for role in ["q", "k", "v"] {
            let kind = r.u32()?;
            let nbytes = r.u64()?;
            let wanted = r.u64()?;
            let role_static: &'static str = match role {
                "q" => "q",
                "k" => "k",
                _ => "v",
            };
            let mismatch = KeylessError::SourceMismatch { layer, role: role_static };
            let w = source(layer, role).ok_or_else(|| mismatch.clone())?;
            let expected_elements =
                u64::from(g.n_embd) * u64::from(g.head_dim) * if role == "q" { u64::from(g.n_head) * 2 } else { u64::from(g.n_head_kv) };
            if w.native_type as i64 != i64::from(kind)
                || nbytes == 0
                || nbytes > expected_elements * 4
                || expected_elements != w.elements
            {
                return Err(mismatch);
            }
            let (block_elements, block_bytes) = block_geometry(kind).ok_or_else(|| mismatch.clone())?;
            if expected_elements % block_elements != 0 || nbytes != expected_elements / block_elements * block_bytes {
                return Err(mismatch);
            }
            let data = w.data.get(..nbytes as usize).ok_or_else(|| mismatch.clone())?;
            if fnv1a64(data) != wanted {
                return Err(KeylessError::Fingerprint { layer, role: role_static });
            }
        }
        let n = heads as usize * DIM * DIM;
        let raw = r.take(n * 4)?;
        let matrices: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4"))).collect();
        if matrices.iter().any(|v| !v.is_finite()) {
            return Err(KeylessError::NonFinite(layer));
        }
        out.push(RoutingLayer { layer, matrices });
    }
    if r.at != bytes.len() {
        return Err(KeylessError::Trailing);
    }
    Ok(Routing { layers: out })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_scaled(heads: usize, scale: f32) -> Vec<f32> {
        let mut m = vec![0.0f32; heads * DIM * DIM];
        for h in 0..heads {
            for d in 0..DIM {
                m[(h * DIM + d) * DIM + d] = scale;
            }
        }
        m
    }

    #[test]
    fn routing_by_identity_scales_the_query_and_heads_wrap_by_block() {
        let (tokens, heads) = (2, 3);
        let mut m = identity_scaled(heads, 1.0);
        for d in 0..DIM {
            m[(2 * DIM + d) * DIM + d] = 2.0; // head 2 doubles
        }
        let mut q: Vec<f32> = (0..tokens * heads * DIM).map(|i| (i % 7) as f32 - 3.0).collect();
        let orig = q.clone();
        route_query(&mut q, &m, tokens, heads).unwrap();
        for block in 0..tokens * heads {
            let k = if block % heads == 2 { 2.0 } else { 1.0 };
            for d in 0..DIM {
                assert_eq!(q[block * DIM + d], k * orig[block * DIM + d]);
            }
        }
    }

    #[test]
    fn routing_matrix_is_output_major() {
        // matrix row 0 sums the first two inputs: out[0] = q0 + q1
        let mut m = vec![0.0f32; DIM * DIM];
        m[0] = 1.0;
        m[1] = 1.0;
        let mut q = vec![0.0f32; DIM];
        q[0] = 3.0;
        q[1] = 4.0;
        route_query(&mut q, &m, 1, 1).unwrap();
        assert_eq!(q[0], 7.0);
        assert!(q[1..].iter().all(|v| *v == 0.0));
        assert_eq!(route_query(&mut [0.0; 10], &m, 1, 1), Err(KeylessError::Geometry));
        assert!(check_route_geometry(8, 24, 256).is_ok());
        assert!(check_route_geometry(8, 24, 128).is_err());
        assert!(check_route_geometry(i64::from(i32::MAX), 24, 256).is_err());
    }

    #[test]
    fn mrope_is_the_cell_index_without_a_table() {
        assert_eq!(mrope_pos(None, 17, 5), 17);
        let tab = [10, 11, 12, 20, 21, 22];
        assert_eq!(mrope_pos(Some(&tab), 1, 0), 20);
        assert_eq!(mrope_pos(Some(&tab), 1, 4), 21); // pair % 3 == 1: h
        assert_eq!(mrope_pos(Some(&tab), 0, 5), 12); // pair % 3 == 2: w
    }

    #[test]
    fn key_reconstruction_rotates_the_first_64_dims_only() {
        let v: Vec<f32> = (0..DIM).map(|i| i as f32 * 0.01).collect();
        // position 0: cos 1, sin 0 -> identity
        let (mut cos, mut sin) = (vec![0.0f32; 4 * 32], vec![0.0f32; 4 * 32]);
        for p in 0..4 {
            for d in 0..32 {
                let a = p as f32 * (d as f32 + 1.0) * 0.1;
                cos[p * 32 + d] = a.cos();
                sin[p * 32 + d] = a.sin();
            }
        }
        assert_eq!(key_from_value(&v, 0, &cos, &sin, None), v);
        let k = key_from_value(&v, 2, &cos, &sin, None);
        assert_eq!(k[64..], v[64..]);
        assert_ne!(k[..64], v[..64]);
        // rotation preserves the norm of each (d, d + 32) pair
        for d in 0..32 {
            let n0 = v[d] * v[d] + v[d + 32] * v[d + 32];
            let n1 = k[d] * k[d] + k[d + 32] * k[d + 32];
            assert!((n0 - n1).abs() < 1e-5);
        }
    }

    // ------------------------------------------------------------------ artifact
    struct Model {
        g: KeylessGeometry,
        // (layer, role) -> (kind, elements, data)
        tensors: Vec<(u32, &'static str, i32, u64, Vec<u8>)>,
    }

    fn small_model() -> Model {
        let mut g = KeylessGeometry::real();
        g.qsa_layers = [3u32, 7].into_iter().collect();
        g.n_head = 2;
        g.n_head_kv = 1;
        g.n_embd = 256;
        let mut tensors = Vec::new();
        for layer in [3u32, 7] {
            for (role, mul) in [("q", 2 * 2u64), ("k", 1), ("v", 1)] {
                let elements = 256 * 256 * mul;
                // Q4_K: 256-element blocks of 144 bytes
                let nbytes = (elements / 256 * 144) as usize;
                let data: Vec<u8> = (0..nbytes).map(|i| ((i * 31 + layer as usize * 7 + role.len()) % 251) as u8).collect();
                tensors.push((layer, role, 12, elements, data));
            }
        }
        Model { g, tensors }
    }

    fn write_artifact(m: &Model, matrix_value: f32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        for v in [1u32, m.g.qsa_layers.len() as u32, m.g.n_head, m.g.head_dim] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // layout of scripts/prepare-keyless-routing.py: "<8s4I", then per layer "<I", 3 x "<IQQ", f32 matrices
        for layer in &m.g.qsa_layers {
            out.extend_from_slice(&layer.to_le_bytes());
            for role in ["q", "k", "v"] {
                let t = m.tensors.iter().find(|t| t.0 == *layer && t.1 == role).unwrap();
                out.extend_from_slice(&(t.2 as u32).to_le_bytes());
                out.extend_from_slice(&(t.4.len() as u64).to_le_bytes());
                out.extend_from_slice(&fnv1a64(&t.4).to_le_bytes());
            }
            for _ in 0..m.g.n_head as usize * DIM * DIM {
                out.extend_from_slice(&matrix_value.to_le_bytes());
            }
        }
        out
    }

    fn lookup<'m>(m: &'m Model) -> impl Fn(u32, &str) -> Option<SourceTensor<'m>> + 'm {
        move |layer, role| {
            m.tensors
                .iter()
                .find(|t| t.0 == layer && t.1 == role)
                .map(|t| SourceTensor { native_type: t.2, elements: t.3, data: &t.4 })
        }
    }

    #[test]
    fn artifact_round_trip_and_each_admission_failure() {
        let m = small_model();
        let good = write_artifact(&m, 0.5);
        let routing = parse_artifact(&good, &m.g, &lookup(&m)).unwrap();
        assert_eq!(routing.layers.len(), 2);
        assert_eq!(routing.layer(7).unwrap().len(), 2 * DIM * DIM);
        assert!(routing.layer(5).is_none());

        let err = |bytes: &[u8]| parse_artifact(bytes, &m.g, &lookup(&m)).unwrap_err();
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(err(&bad), KeylessError::Header);
        let mut bad = good.clone();
        bad[8] = 2; // version
        assert_eq!(err(&bad), KeylessError::Header);
        let mut bad = good.clone();
        bad[12] = 3; // layers
        assert_eq!(err(&bad), KeylessError::Header);
        let mut bad = good.clone();
        bad[20] = 128; // head_dim
        assert_eq!(err(&bad), KeylessError::Header);
        let mut bad = good.clone();
        bad[24] = 5; // first layer id is not a QSA layer
        assert_eq!(err(&bad), KeylessError::InvalidLayer(5));
        assert_eq!(err(&good[..good.len() - 1]), KeylessError::Truncated);
        let mut bad = good.clone();
        bad.push(0);
        assert_eq!(err(&bad), KeylessError::Trailing);
        // matrix NaN
        let mut bad = good.clone();
        let at = 24 + 4 + 3 * 20 + 16;
        bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(err(&bad), KeylessError::NonFinite(3));
        // a different source tensor: fingerprint
        let mut other = small_model();
        other.tensors[0].4[3] ^= 0xFF;
        assert_eq!(
            parse_artifact(&good, &m.g, &lookup(&other)).unwrap_err(),
            KeylessError::Fingerprint { layer: 3, role: "q" }
        );
        // a different encoding
        let mut other = small_model();
        other.tensors[1].2 = 14;
        assert_eq!(
            parse_artifact(&good, &m.g, &lookup(&other)).unwrap_err(),
            KeylessError::SourceMismatch { layer: 3, role: "k" }
        );
        // duplicate layer
        let mut dup = good.clone();
        let layer_len = 4 + 60 + m.g.n_head as usize * DIM * DIM * 4;
        let first = dup[24..24 + 4].to_vec();
        dup[24 + layer_len..24 + layer_len + 4].copy_from_slice(&first);
        assert_eq!(err(&dup), KeylessError::InvalidLayer(3));
    }

    #[test]
    fn block_geometry_table() {
        assert_eq!(block_geometry(42), Some((64, 18)));
        assert_eq!(block_geometry(8), Some((32, 34)));
        assert_eq!(block_geometry(12), Some((256, 144)));
        assert_eq!(block_geometry(14), Some((256, 210)));
        assert_eq!(block_geometry(1), None);
    }
}
