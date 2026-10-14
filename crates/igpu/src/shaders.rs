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

/// `C[m][n] = sum over blocks of f32(sum of int8 products) * act_scale * weight_scale`.
///
/// Bindings: 0 dims `{m, n, nb, pad}`; 1 weight quant words; 2 weight scale words; 3 activation quant
/// words (8 per 32-element block); 4 activation scales (f32 per block); 5 output (f32, `[m][n]`).
/// Q8_0 weights: 8 int8 words per block, scales as half floats, two per word. MXFP4 weights: 4 nibble
/// words per block (byte `j` holds element `j` low and element `j + 16` high, as in ggml), scales as E8M0
/// bytes, four per word.
pub fn gemm(kind: WeightKind, tm: u32, tn: u32) -> String {
    let bm = 8 * tm;
    let bn = 8 * tn;
    let mut declare_acc = String::new();
    let mut declare_sum = String::new();
    let mut operands = String::new();
    let mut multiply = String::new();
    let mut scale = String::new();
    let mut store = String::new();
    for i in 0..tm {
        for j in 0..tn {
            declare_acc += &format!("    var acc_{i}_{j} = 0.0;\n");
            declare_sum += &format!("        var s_{i}_{j} = 0;\n");
            multiply += &format!("            s_{i}_{j} += dot4I8Packed(a{i}, b{j});\n");
            scale += &format!("        acc_{i}_{j} += f32(s_{i}_{j}) * (sa{i} * sw{j});\n");
            store += &format!(
                "    {{ let r = row0 + ty * {tm}u + {i}u; let cc = col0 + tx * {tn}u + {j}u; if (r < dims.m && cc < dims.n) {{ var v = acc_{i}_{j}; if ((dims.flags & 1u) != 0u) {{ v += bias[cc]; }} if ((dims.flags & 2u) != 0u) {{ v += c[r * dims.n + cc]; }} c[r * dims.n + cc] = v; }} }}\n"
            );
        }
    }
    for i in 0..tm {
        operands += &format!("            let a{i} = tile_a[kk * BM + {i}u * 8u + ty];\n");
    }
    for j in 0..tn {
        operands += &format!("            let b{j} = tile_b[kk * BN + {j}u * 8u + tx];\n");
    }
    let mut scales = String::new();
    for i in 0..tm {
        scales += &format!("        let sa{i} = sa_tile[ty * {tm}u + {i}u];\n");
    }
    for j in 0..tn {
        scales += &format!("        let sw{j} = sw_tile[tx * {tn}u + {j}u];\n");
    }
    let loads_a = bm * 8 / 64;
    let loads_b = bn * 8 / 64;
    let (weight_word, weight_scale) = match kind {
        WeightKind::Q8_0 => (
            // eight int8 words per block, read as they are
            "wq[(col0 + r) * dims.nb * 8u + kb * 8u + w]".to_owned(),
            // half float: two scales per word
            "let s = (col0 + r) * dims.nb + kb; let word = ws[s / 2u]; let pair = unpack2x16float(word); sw_tile[r] = select(pair.x, pair.y, (s & 1u) == 1u);".to_owned(),
        ),
        WeightKind::Mxfp4 => (
            // output word w: elements 4w..4w+3; words 0..3 take the low nibbles of nibble word w, words
            // 4..7 the high nibbles of nibble word w - 4
            "decode_mxfp4(wq[((col0 + r) * dims.nb + kb) * 4u + (w & 3u)], w >= 4u)".to_owned(),
            "let s = (col0 + r) * dims.nb + kb; let e = (ws[s / 4u] >> (8u * (s & 3u))) & 255u; sw_tile[r] = bitcast<f32>(select(0x00200000u << e, (e - 1u) << 23u, e >= 2u));".to_owned(),
        ),
    };
    format!(
        r#"
requires packed_4x8_integer_dot_product;

struct Dims {{ m: u32, n: u32, nb: u32, flags: u32 }}   // flags: 1 adds bias[n], 2 adds the existing output
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> wq: array<u32>;
@group(0) @binding(2) var<storage, read> ws: array<u32>;
@group(0) @binding(3) var<storage, read> aq: array<u32>;
@group(0) @binding(4) var<storage, read> asc: array<f32>;
@group(0) @binding(5) var<storage, read_write> c: array<f32>;
@group(0) @binding(6) var<storage, read> bias: array<f32>;

const BM: u32 = {bm}u;
const BN: u32 = {bn}u;

var<workgroup> tile_a: array<u32, {ta}>;
var<workgroup> tile_b: array<u32, {tb}>;
var<workgroup> sa_tile: array<f32, {bm}>;
var<workgroup> sw_tile: array<f32, {bn}>;

// the MXFP4 value table (twice the E2M1 value) as magnitudes packed one per nibble: 0 1 2 3 4 6 8 12
fn mxfp4_magnitude(nibble: u32) -> i32 {{
    return i32((0xC8643210u >> (4u * (nibble & 7u))) & 15u);
}}

// four nibbles (taken from the low or the high half of each byte of `word`) as four packed int8 values
fn decode_mxfp4(word: u32, high: bool) -> u32 {{
    var out = 0u;
    for (var t = 0u; t < 4u; t++) {{
        let byte = (word >> (8u * t)) & 255u;
        let nibble = select(byte & 15u, byte >> 4u, high);
        let magnitude = mxfp4_magnitude(nibble);
        let value = select(magnitude, -magnitude, nibble >= 8u);
        out |= (u32(value) & 255u) << (8u * t);
    }}
    return out;
}}

@compute @workgroup_size(8, 8)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
    let tx = lid.x;
    let ty = lid.y;
    let flat = ty * 8u + tx;
    let row0 = wid.y * BM;
    let col0 = wid.x * BN;
{declare_acc}
    for (var kb = 0u; kb < dims.nb; kb++) {{
        for (var i = 0u; i < {loads_a}u; i++) {{
            let idx = flat + i * 64u;
            let r = idx / 8u;
            let w = idx % 8u;
            var v = 0u;
            if (row0 + r < dims.m) {{ v = aq[(row0 + r) * dims.nb * 8u + kb * 8u + w]; }}
            tile_a[w * BM + (r % {tm}u) * 8u + r / {tm}u] = v;
        }}
        for (var i = 0u; i < {loads_b}u; i++) {{
            let idx = flat + i * 64u;
            let r = idx / 8u;
            let w = idx % 8u;
            var v = 0u;
            if (col0 + r < dims.n) {{ v = {weight_word}; }}
            tile_b[w * BN + (r % {tn}u) * 8u + r / {tn}u] = v;
        }}
        if (flat < BM) {{
            var v = 0.0;
            if (row0 + flat < dims.m) {{ v = asc[(row0 + flat) * dims.nb + kb]; }}
            sa_tile[flat] = v;
        }}
        if (flat < BN) {{
            let r = flat;
            sw_tile[r] = 0.0;
            if (col0 + r < dims.n) {{ {weight_scale} }}
        }}
        workgroupBarrier();
{declare_sum}        for (var kk = 0u; kk < 8u; kk++) {{
{operands}{multiply}        }}
{scales}{scale}        workgroupBarrier();
    }}
{store}}}
"#,
        ta = bm * 8,
        tb = bn * 8,
    )
}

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
        asc[row * p.nb + b] = unpack2x16float(pack2x16float(vec2<f32>(d, 0.0))).x;
    }
}
"#;
