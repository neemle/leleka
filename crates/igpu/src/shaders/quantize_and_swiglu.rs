//! The activation quantization and the SwiGLU-with-quantization kernels.

#[allow(unused_imports)]
use super::*;


/// Quantize `rows` rows of `e` floats to Q8_0 (the quantizer of [`RMSNORM_QUANT`] without the norm).
///
/// Bindings: 0 params `{rows, e, nb, pad}`; 1 input; 2 quantized words; 3 block scales (half-rounded f32).
/// One thread per block.
pub const QUANTIZE: &str = r#"
struct P { rows: u32, e: u32, nb: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> aq: array<u32>;
@group(0) @binding(3) var<storage, read_write> asc: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let flat = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (flat >= p.rows * p.nb) { return; }
    let row = flat / p.nb;
    let b = flat % p.nb;
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) {
        amax = max(amax, abs(x[row * p.e + b * 32u + i]));
    }
    let d = amax / 127.0;
    var id = 0.0;
    if (d != 0.0) { id = 1.0 / d; }
    for (var wd = 0u; wd < 8u; wd++) {
        var packed = 0u;
        for (var j = 0u; j < 4u; j++) {
            let q = i32(clamp(round(x[row * p.e + b * 32u + wd * 4u + j] * id), -127.0, 127.0));
            packed |= (u32(q) & 255u) << (8u * j);
        }
        aq[flat * 8u + wd] = packed;
    }
    asc[flat] = f16_round(d);
}
"#;

/// The gpt-oss expert activation (`gate` clamped from above, `linear` clamped to `[-limit, limit]`,
/// `gate * sigmoid(alpha * gate) * (linear + 1)`) followed by Q8_0 quantization of each row.
///
/// Bindings: 0 params `{rows, n, nb, alpha, limit, pad, pad, pad}`; 1 gate (`[rows][n]`); 2 up; 3 quantized
/// words; 4 block scales. One thread per block.
pub const SWIGLU_QUANT: &str = r#"
struct P { rows: u32, n: u32, nb: u32, alpha: f32, limit: f32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> aq: array<u32>;
@group(0) @binding(4) var<storage, read_write> asc: array<f32>;

fn act(g: f32, u: f32) -> f32 {
    let x = min(g, p.limit);
    let y = clamp(u, -p.limit, p.limit);
    let sigmoid = 1.0 / (1.0 + exp(p.alpha * -x));
    return x * sigmoid * (1.0 + y);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let flat = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (flat >= p.rows * p.nb) { return; }
    let row = flat / p.nb;
    let b = flat % p.nb;
    let base = row * p.n + b * 32u;
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) {
        amax = max(amax, abs(act(gate[base + i], up[base + i])));
    }
    let d = amax / 127.0;
    var id = 0.0;
    if (d != 0.0) { id = 1.0 / d; }
    for (var wd = 0u; wd < 8u; wd++) {
        var packed = 0u;
        for (var j = 0u; j < 4u; j++) {
            let k = base + wd * 4u + j;
            let q = i32(clamp(round(act(gate[k], up[k]) * id), -127.0, 127.0));
            packed |= (u32(q) & 255u) << (8u * j);
        }
        aq[flat * 8u + wd] = packed;
    }
    asc[flat] = f16_round(d);
}
"#;
