//! The kernel that stores keys and values into the cache.

#[allow(unused_imports)]
use super::*;


/// Store `m` rows of `kw` floats into a half-precision cache at positions `pos0..` (two halves per word,
/// `[position][kw / 2]` words).
///
/// Bindings: 0 params `{m, kw, pos0, pad}`; 1 source floats; 2 cache words. One thread per word.
pub const KV_STORE: &str = r#"
struct P { m: u32, kw: u32, pos0: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let flat = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let hw = p.kw / 2u;
    if (flat >= p.m * hw) { return; }
    let t = flat / hw;
    let j = flat % hw;
    dst[(p.pos0 + t) * hw + j] = pack2x16float(vec2<f32>(src[t * p.kw + 2u * j], src[t * p.kw + 2u * j + 1u]));
}
"#;
