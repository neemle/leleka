//! The attention kernel.

#[allow(unused_imports)]
use super::*;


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
