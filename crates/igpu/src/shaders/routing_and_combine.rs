//! The expert router and the weighted combine of expert outputs.

#[allow(unused_imports)]
use super::*;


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
