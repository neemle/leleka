//! The WGSL text of the integer matrix product: the fixed part, with `{name}` holes that `gemm` fills.

/// Holes: `bm bn nbk ta tb sam swn tm tn loads_a loads_b a_row` (numbers), `extra_bindings setup` (plain or grouped
/// product), `weight_word weight_scale` (weight format) and the unrolled `declare_acc declare_sum operands multiply
/// scales scale store`. Braces outside a hole are WGSL.
pub(super) const TEMPLATE: &str = r#"
requires packed_4x8_integer_dot_product;

struct Dims { m: u32, n: u32, nb: u32, flags: u32 }   // flags: 1 adds bias[n], 2 adds the existing output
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
fn mxfp4_magnitude(nibble: u32) -> i32 {
    return i32((0xC8643210u >> (4u * (nibble & 7u))) & 15u);
}

// four nibbles (taken from the low or the high half of each byte of `word`) as four packed int8 values
fn decode_mxfp4(word: u32, high: bool) -> u32 {
    var out = 0u;
    for (var t = 0u; t < 4u; t++) {
        let byte = (word >> (8u * t)) & 255u;
        let nibble = select(byte & 15u, byte >> 4u, high);
        let magnitude = mxfp4_magnitude(nibble);
        let value = select(magnitude, -magnitude, nibble >= 8u);
        out |= (u32(value) & 255u) << (8u * t);
    }
    return out;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
    let tx = lid.x;
    let ty = lid.y;
    let flat = ty * 8u + tx;
{setup}
    let col0 = wid.x * BN;
{declare_acc}
    for (var kb0 = 0u; kb0 < dims.nb; kb0 += NBK) {
        for (var sub = 0u; sub < NBK; sub++) {
            let kb = kb0 + sub;
            let live = kb < dims.nb;
            for (var i = 0u; i < {loads_a}u; i++) {
                let idx = flat + i * 64u;
                let r = idx / 8u;
                let w = idx % 8u;
                var v = 0u;
                if (live && row0 + r < rows_valid) { v = aq[{a_row} * dims.nb * 8u + kb * 8u + w]; }
                tile_a[(sub * 8u + w) * BM + (r % {tm}u) * 8u + r / {tm}u] = v;
            }
            for (var i = 0u; i < {loads_b}u; i++) {
                let idx = flat + i * 64u;
                let r = idx / 8u;
                let w = idx % 8u;
                var v = 0u;
                if (live && col0 + r < dims.n) { v = {weight_word}; }
                tile_b[(sub * 8u + w) * BN + (r % {tn}u) * 8u + r / {tn}u] = v;
            }
            if (flat < BM) {
                var v = 0.0;
                if (live && row0 + flat < rows_valid) { let r = flat; v = asc[{a_row} * dims.nb + kb]; }
                sa_tile[sub * BM + flat] = v;
            }
            if (flat < BN) {
                let r = flat;
                sw_tile[sub * BN + r] = 0.0;
                if (live && col0 + r < dims.n) { {weight_scale} }
            }
        }
        workgroupBarrier();
        for (var sub = 0u; sub < NBK; sub++) {
{declare_sum}        for (var kk = 0u; kk < 8u; kk++) {
{operands}{multiply}        }
{scales}{scale}        }
        workgroupBarrier();
    }
{store}}
"#;
