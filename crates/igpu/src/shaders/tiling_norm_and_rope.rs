//! Tile sizes of the matrix product and the RMSNorm-with-quantization and RoPE kernels.

#[allow(unused_imports)]
use super::*;


/// Outputs per thread along the activation rows (`m`) and the weight rows (`n`); a workgroup is 8 x 8
/// threads, so it covers `8 * TM` by `8 * TN` outputs. 4 x 4 measured best on the reference iGPU (about
/// 0.7 TOPS); 8 x 8 needs more registers than a thread has and spills (0.45 TOPS).
pub const TILE_M: u32 = 4;
pub const TILE_N: u32 = 4;

/// RMSNorm of `m` rows of `e` floats followed by Q8_0 quantization of the result.
///
/// Bindings: 0 params `{m, e, nb, eps}`; 1 input `x` (`[m][e]`); 2 norm weights (`[e]`); 3 normalized rows
/// (f32, `[m][e]`, for the router); 4 quantized words (`[m][nb][8]`); 5 block scales (f32, already rounded to
/// half precision like ggml's, `[m][nb]`). One workgroup per row. The sum of squares is f32 here (the CPU
/// decoder sums in f64); the quantizer follows ggml's reference: `d = amax / 127`, `q = round_even(x / d)`.
pub const RMSNORM_QUANT: &str = r#"
struct P { m: u32, e: u32, nb: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> h: array<f32>;
@group(0) @binding(4) var<storage, read_write> aq: array<u32>;
@group(0) @binding(5) var<storage, read_write> asc: array<f32>;

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let t = lid.x;
    var s = 0.0;
    for (var i = t; i < p.e; i += 256u) {
        let v = x[row * p.e + i];
        s += v * v;
    }
    partial[t] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (t < stride) { partial[t] += partial[t + stride]; }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(partial[0] / f32(p.e) + p.eps);
    for (var b = t; b < p.nb; b += 256u) {
        var amax = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let k = b * 32u + i;
            amax = max(amax, abs(x[row * p.e + k] * scale * w[k]));
        }
        let d = amax / 127.0;
        var id = 0.0;
        if (d != 0.0) { id = 1.0 / d; }
        for (var wd = 0u; wd < 8u; wd++) {
            var packed = 0u;
            for (var j = 0u; j < 4u; j++) {
                let k = b * 32u + wd * 4u + j;
                let hv = x[row * p.e + k] * scale * w[k];
                h[row * p.e + k] = hv;
                let q = i32(clamp(round(hv * id), -127.0, 127.0));
                packed |= (u32(q) & 255u) << (8u * j);
            }
            aq[(row * p.nb + b) * 8u + wd] = packed;
        }
        asc[row * p.nb + b] = f16_round(d);
    }
}
"#;

/// Rotary embedding in place: `x` is `[m][heads][hd]` floats, `rot` the `(cos, sin)` pairs of each token's
/// position (`[m][hd / 2][2]`, computed on the CPU by the decoder's own `Yarn::rotation`, so both sides use
/// the same table). NeoX layout: pair `i` is `(x[i], x[i + hd / 2])`.
///
/// Bindings: 0 params `{m, heads, hd, pad}`; 1 `x` (read-write); 2 `rot`. One thread per rotary pair.
pub const ROPE: &str = r#"
struct P { m: u32, heads: u32, hd: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> rot: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let flat = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    let half = p.hd / 2u;
    if (flat >= p.m * p.heads * half) { return; }
    let i = flat % half;
    let head = (flat / half) % p.heads;
    let t = flat / (half * p.heads);
    let c = rot[(t * half + i) * 2u];
    let s = rot[(t * half + i) * 2u + 1u];
    let base = (t * p.heads + head) * p.hd + i;
    let a = x[base];
    let b = x[base + half];
    x[base] = a * c - b * s;
    x[base + half] = a * s + b * c;
}
"#;
