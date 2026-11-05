//! WGSL source for the matrix-product kernels, generated as text.
//!
//! The generator writes every accumulator and operand as a named scalar. That is not style: a first version
//! with dynamically indexed private arrays ran 4-6 times slower because the driver spilled them to scratch
//! memory (see `experiments/igpu-spike`).

use crate::WeightKind;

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

/// Causal attention with a learned sink for `m` tokens at positions `pos0..` over a half-precision cache,
/// grouped-query: one workgroup per (token, KV head) serves the 8 query heads that share that KV head, so
/// each key and value block is read once for all 8 (the same blocking the CPU kernels use).
///
/// 256 threads = 8 heads x 32 lanes. A block of 32 keys at a time: the block's K and V are unpacked to shared
/// memory as `vec4`s (a `vec4` load serves four multiply-adds; scalar loads dominated the first version), lane
/// `j` of head `h` scores key `j`, then an online softmax (running max starting at the sink logit, running
/// sum starting at 1 for the sink) folds the block in. For the weighted sum, a head's 32 lanes split into two
/// halves of 16 that take half of the block's keys each and own 4 output dimensions apiece; the halves are
/// added at the end. `window` is 0 for full attention or the sliding-window length.
///
/// Bindings: 0 params `{m, pos0, window, kw, qw, scale, pad, pad}`; 1 queries `[m][qw]`; 2 key cache words;
/// 3 value cache words; 4 sinks (per query head); 5 output `[m][qw]`. Head dimension 64, group 8.
pub const ATTENTION: &str = r#"
struct P { m: u32, pos0: u32, window: u32, kw: u32, qw: u32, scale: f32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<u32>;
@group(0) @binding(3) var<storage, read> vc: array<u32>;
@group(0) @binding(4) var<storage, read> sinks: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;

const G: u32 = 8u;
const HD: u32 = 64u;
const HD4: u32 = 16u;   // head dimension in vec4s
const KB: u32 = 32u;
const KS: u32 = 17u;    // padded row of the key block in vec4s: lanes read different rows at the same column

var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> ks: array<vec4<f32>, 544>;   // KB * KS
var<workgroup> vs: array<vec4<f32>, 512>;   // KB * HD4
var<workgroup> sc: array<vec4<f32>, 64>;    // G * KB / 4
var<workgroup> pr: array<f32, 256>;
var<workgroup> pr4: array<vec4<f32>, 64>;
var<workgroup> half_sum: array<vec4<f32>, 256>;   // G * 32 lanes

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kvh = wid.x;
    let t = wid.y;
    let tid = lid.x;
    let h = tid / 32u;
    let lane = tid % 32u;
    let pos = p.pos0 + t;
    var first = 0u;
    if (p.window != 0u && pos + 1u > p.window) { first = pos + 1u - p.window; }
    let n = pos + 1u - first;
    let head = kvh * G + h;
    for (var i = tid; i < G * HD4; i += 256u) {
        let b = t * p.qw + kvh * G * HD + i * 4u;
        qs[i] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
    }
    var m = sinks[head];
    var l = 1.0;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let d4 = lane % HD4;       // output dimensions 4 * d4 .. 4 * d4 + 3
    let half = lane / HD4;     // which half of the block's keys this lane accumulates
    for (var base = 0u; base < n; base += KB) {
        workgroupBarrier();
        // 32 keys x 16 vec4 each of K and V: two words (four halves) per thread step
        for (var i = tid; i < KB * HD4; i += 256u) {
            let j = i / HD4;
            let c = i % HD4;
            var kv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            var vv = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            if (base + j < n) {
                let widx = ((first + base + j) * p.kw + kvh * HD) / 2u + c * 2u;
                let k0 = unpack2x16float(kc[widx]);
                let k1 = unpack2x16float(kc[widx + 1u]);
                let v0 = unpack2x16float(vc[widx]);
                let v1 = unpack2x16float(vc[widx + 1u]);
                kv = vec4<f32>(k0.x, k0.y, k1.x, k1.y);
                vv = vec4<f32>(v0.x, v0.y, v1.x, v1.y);
            }
            ks[j * KS + c] = kv;
            vs[j * HD4 + c] = vv;
        }
        workgroupBarrier();
        var s = 0.0;
        for (var c = 0u; c < HD4; c++) {
            s += dot(qs[h * HD4 + c], ks[lane * KS + c]);
        }
        s *= p.scale;
        if (base + lane >= n) { s = -3.0e38; }
        sc[h * 8u + lane / 4u][lane % 4u] = s;
        workgroupBarrier();
        var mx = sc[h * 8u];
        for (var i = 1u; i < 8u; i++) { mx = max(mx, sc[h * 8u + i]); }
        let mnew = max(m, max(max(mx.x, mx.y), max(mx.z, mx.w)));
        let alpha = exp(m - mnew);
        let pj = exp(s - mnew);
        pr[h * KB + lane] = pj;
        pr4[h * 8u + lane / 4u][lane % 4u] = pj;
        workgroupBarrier();
        var sum4 = pr4[h * 8u];
        for (var i = 1u; i < 8u; i++) { sum4 += pr4[h * 8u + i]; }
        var part = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var i = 0u; i < KB / 2u; i++) {
            let j = half * (KB / 2u) + i;
            part += pr[h * KB + j] * vs[j * HD4 + d4];
        }
        l = l * alpha + (sum4.x + sum4.y + sum4.z + sum4.w);
        acc = acc * alpha + part;
        m = mnew;
    }
    half_sum[h * 32u + lane] = acc;
    workgroupBarrier();
    if (lane < HD4) {
        let total = (half_sum[h * 32u + lane] + half_sum[h * 32u + HD4 + lane]) / l;
        let b = t * p.qw + head * HD + lane * 4u;
        o[b] = total.x;
        o[b + 1u] = total.y;
        o[b + 2u] = total.z;
        o[b + 3u] = total.w;
    }
}
"#;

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

/// Router logits (`h x w^T + bias`), the 4 largest (ties to the lower index) and the softmax over exactly
/// those, for 32 experts: `ids[t][slot]`, `weights[t][slot]` in descending logit order.
///
/// Bindings: 0 params `{m, e, pad, pad}`; 1 normalized rows `[m][e]`; 2 router weights `[32][e]`; 3 router
/// bias `[32]`; 4 chosen expert ids; 5 their weights. One workgroup per token; 256 threads = 32 experts x 8
/// partial sums.
pub const ROUTER: &str = r#"
struct P { m: u32, e: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> wts: array<f32>;

var<workgroup> partial: array<f32, 256>;
var<workgroup> logits: array<f32, 32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = wid.x;
    let ex = lid.x / 8u;
    let part = lid.x % 8u;
    var s = 0.0;
    for (var i = part; i < p.e; i += 8u) {
        s += h[t * p.e + i] * w[ex * p.e + i];
    }
    partial[lid.x] = s;
    workgroupBarrier();
    if (lid.x < 32u) {
        var total = 0.0;
        for (var j = 0u; j < 8u; j++) { total += partial[lid.x * 8u + j]; }
        logits[lid.x] = total + bias[lid.x];
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        var taken = 0u;           // bit set per expert already chosen
        var chosen: array<u32, 4>;
        var value: array<f32, 4>;
        for (var k = 0u; k < 4u; k++) {
            var best = 0u;
            var best_value = -3.0e38;
            var found = false;
            for (var j = 0u; j < 32u; j++) {
                if ((taken & (1u << j)) == 0u && (!found || logits[j] > best_value)) {
                    best = j;
                    best_value = logits[j];
                    found = true;
                }
            }
            taken |= 1u << best;
            chosen[k] = best;
            value[k] = best_value;
        }
        let top = value[0];
        var sum = 0.0;
        var ex_v: array<f32, 4>;
        for (var k = 0u; k < 4u; k++) {
            ex_v[k] = exp(value[k] - top);
            sum += ex_v[k];
        }
        for (var k = 0u; k < 4u; k++) {
            ids[t * 4u + k] = chosen[k];
            wts[t * 4u + k] = ex_v[k] / sum;
        }
    }
}
"#;

/// `x[t][r] += sum over slots (in slot order) of weight[t][slot] * down[entry[t][slot]][r]`: the weighted
/// sum of a token's expert outputs added to the residual.
///
/// Bindings: 0 params `{m, e, k, pad}`; 1 expert outputs `[entries][e]`; 2 entry index per (token, slot);
/// 3 weights `[m][k]`; 4 residual `x` (`[m][e]`, read-write). One thread per element.
pub const MOE_COMBINE: &str = r#"
struct P { m: u32, e: u32, k: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> down: array<f32>;
@group(0) @binding(2) var<storage, read> entry_of: array<u32>;
@group(0) @binding(3) var<storage, read> wts: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let flat = (wid.y * nwg.x + wid.x) * 256u + lid.x;
    if (flat >= p.m * p.e) { return; }
    let t = flat / p.e;
    let r = flat % p.e;
    var acc = 0.0;
    for (var k = 0u; k < p.k; k++) {
        acc += wts[t * p.k + k] * down[entry_of[t * p.k + k] * p.e + r];
    }
    x[flat] += acc;
}
"#;

/// `f16_round(x)`: round a non-negative float to the nearest half-precision value (ties to even), as a
/// float. ggml stores the scale of a Q8_0 block as a half, so the product must use the rounded scale. The
/// round trip through `pack2x16float`/`unpack2x16float` is not usable: the compiler folds it away.
const F16_ROUND: &str = r#"
fn f16_round(x: f32) -> f32 {
    if (x < 6.103515625e-5) {
        return round(x * 16777216.0) / 16777216.0;
    }
    let b = bitcast<u32>(x);
    return bitcast<f32>((b + 0x0FFFu + ((b >> 13u) & 1u)) & 0xFFFFE000u);
}
"#;

mod gemm;
#[allow(unused_imports)]
pub use gemm::*;
