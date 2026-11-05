//! Moved out of the parent module by STRA-338: fn gemm, fn with_helpers.

#[allow(unused_imports)]
use super::*;


/// `C[m][n] = sum over blocks of f32(sum of int8 products) * act_scale * weight_scale`.
///
/// Bindings: 0 dims `{m, n, nb, pad}`; 1 weight quant words; 2 weight scale words; 3 activation quant
/// words (8 per 32-element block); 4 activation scales (f32 per block); 5 output (f32, `[m][n]`).
/// Q8_0 weights: 8 int8 words per block, scales as half floats, two per word. MXFP4 weights: 4 nibble
/// words per block (byte `j` holds element `j` low and element `j + 16` high, as in ggml), scales as E8M0
/// bytes, four per word.
pub fn gemm(kind: WeightKind, tm: u32, tn: u32, moe: bool) -> String {
    // Blocks of the shared dimension staged per barrier pair. Two measured 20% faster for MXFP4 (the weight
    // decode and the barriers amortize over more dot products); for Q8_0 it halved the speed (probably
    // register pressure), so Q8_0 keeps one.
    let nbk: u32 = match kind {
        WeightKind::Mxfp4 => 2,
        WeightKind::Q8_0 => 1,
    };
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
                "    {{ let r = row0 + ty * {tm}u + {i}u; let cc = col0 + tx * {tn}u + {j}u; if (r < rows_valid && cc < dims.n) {{ var v = acc_{i}_{j}; if ((dims.flags & 1u) != 0u) {{ v += bias[wbase + cc]; }} if ((dims.flags & 2u) != 0u) {{ v += c[(out_base + r) * dims.n + cc]; }} c[(out_base + r) * dims.n + cc] = v; }} }}\n"
            );
        }
    }
    for i in 0..tm {
        operands +=
            &format!("            let a{i} = tile_a[(sub * 8u + kk) * BM + {i}u * 8u + ty];\n");
    }
    for j in 0..tn {
        operands +=
            &format!("            let b{j} = tile_b[(sub * 8u + kk) * BN + {j}u * 8u + tx];\n");
    }
    let mut scales = String::new();
    for i in 0..tm {
        scales += &format!("        let sa{i} = sa_tile[sub * BM + ty * {tm}u + {i}u];\n");
    }
    for j in 0..tn {
        scales += &format!("        let sw{j} = sw_tile[sub * BN + tx * {tn}u + {j}u];\n");
    }
    let loads_a = bm * 8 / 64;
    let loads_b = bn * 8 / 64;
    let (weight_word, weight_scale) = match kind {
        WeightKind::Q8_0 => (
            // eight int8 words per block, read as they are
            "wq[(wbase + col0 + r) * dims.nb * 8u + kb * 8u + w]".to_owned(),
            // half float: two scales per word
            "let s = (wbase + col0 + r) * dims.nb + kb; let word = ws[s / 2u]; let pair = unpack2x16float(word); sw_tile[sub * BN + r] = select(pair.x, pair.y, (s & 1u) == 1u);".to_owned(),
        ),
        WeightKind::Mxfp4 => (
            // output word w: elements 4w..4w+3; words 0..3 take the low nibbles of nibble word w, words
            // 4..7 the high nibbles of nibble word w - 4
            "decode_mxfp4(wq[((wbase + col0 + r) * dims.nb + kb) * 4u + (w & 3u)], w >= 4u)".to_owned(),
            "let s = (wbase + col0 + r) * dims.nb + kb; let e = (ws[s / 4u] >> (8u * (s & 3u))) & 255u; sw_tile[sub * BN + r] = bitcast<f32>(select(0x00200000u << e, (e - 1u) << 23u, e >= 2u));".to_owned(),
        ),
    };
    // Plain products tile the activation rows by workgroup row. The grouped (mixture-of-experts) variant
    // takes its tile from a table: the expert, the first compact row and the row count; the weight rows
    // start at `expert * n`, the activation row of compact row `i` is `rowmap[i]` (or `i` itself when
    // flag 4 is clear), and the output is the compact `[entries][n]` array.
    let (extra_bindings, setup, a_row) = if moe {
        (
            "@group(0) @binding(7) var<storage, read> tiles: array<u32>;\n@group(0) @binding(8) var<storage, read> rowmap: array<u32>;",
            "    let tile_at = wid.y * 4u;\n    let expert = tiles[tile_at];\n    let start = tiles[tile_at + 1u];\n    let rows_valid = tiles[tile_at + 2u];\n    let row0 = 0u;\n    let wbase = expert * dims.n;\n    let out_base = start;",
            "select(start + r, rowmap[start + r], (dims.flags & 4u) != 0u)",
        )
    } else {
        (
            "",
            "    let row0 = wid.y * BM;\n    let rows_valid = dims.m;\n    let wbase = 0u;\n    let out_base = 0u;",
            "(row0 + r)",
        )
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
{extra_bindings}

const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const NBK: u32 = {nbk}u;

var<workgroup> tile_a: array<u32, {ta}>;   // NBK blocks
var<workgroup> tile_b: array<u32, {tb}>;
var<workgroup> sa_tile: array<f32, {sam}>;
var<workgroup> sw_tile: array<f32, {swn}>;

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
{setup}
    let col0 = wid.x * BN;
{declare_acc}
    for (var kb0 = 0u; kb0 < dims.nb; kb0 += NBK) {{
        for (var sub = 0u; sub < NBK; sub++) {{
            let kb = kb0 + sub;
            let live = kb < dims.nb;
            for (var i = 0u; i < {loads_a}u; i++) {{
                let idx = flat + i * 64u;
                let r = idx / 8u;
                let w = idx % 8u;
                var v = 0u;
                if (live && row0 + r < rows_valid) {{ v = aq[{a_row} * dims.nb * 8u + kb * 8u + w]; }}
                tile_a[(sub * 8u + w) * BM + (r % {tm}u) * 8u + r / {tm}u] = v;
            }}
            for (var i = 0u; i < {loads_b}u; i++) {{
                let idx = flat + i * 64u;
                let r = idx / 8u;
                let w = idx % 8u;
                var v = 0u;
                if (live && col0 + r < dims.n) {{ v = {weight_word}; }}
                tile_b[(sub * 8u + w) * BN + (r % {tn}u) * 8u + r / {tn}u] = v;
            }}
            if (flat < BM) {{
                var v = 0.0;
                if (live && row0 + flat < rows_valid) {{ let r = flat; v = asc[{a_row} * dims.nb + kb]; }}
                sa_tile[sub * BM + flat] = v;
            }}
            if (flat < BN) {{
                let r = flat;
                sw_tile[sub * BN + r] = 0.0;
                if (live && col0 + r < dims.n) {{ {weight_scale} }}
            }}
        }}
        workgroupBarrier();
        for (var sub = 0u; sub < NBK; sub++) {{
{declare_sum}        for (var kk = 0u; kk < 8u; kk++) {{
{operands}{multiply}        }}
{scales}{scale}        }}
        workgroupBarrier();
    }}
{store}}}
"#,
        nbk = nbk,
        ta = bm * 8 * nbk,
        tb = bn * 8 * nbk,
        sam = bm * nbk,
        swn = bn * nbk,
        extra_bindings = extra_bindings,
        setup = setup,
        a_row = a_row,
    )
}

/// A kernel source with the shared helper functions in front.
pub fn with_helpers(source: &str) -> String {
    format!("{F16_ROUND}{source}")
}
