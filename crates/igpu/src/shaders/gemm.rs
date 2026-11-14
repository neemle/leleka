//! WGSL source generator for the tiled Q8_0 / MXFP4 integer GEMM (plain and mixture-of-experts row source): fills the
//! shared template with tile sizes, unrolled accumulators, weight-format and row-source parts.

use super::{F16_ROUND, WeightKind};
use super::gemm_template::TEMPLATE;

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
    let numbers = [
        ("nbk", nbk),
        ("ta", bm * 8 * nbk),
        ("tb", bn * 8 * nbk),
        ("sam", bm * nbk),
        ("swn", bn * nbk),
        ("bm", bm),
        ("bn", bn),
        ("tm", tm),
        ("tn", tn),
        ("loads_a", bm * 8 / 64),
        ("loads_b", bn * 8 / 64),
    ];
    let mut holes: Vec<(&str, String)> = numbers.iter().map(|(name, n)| (*name, n.to_string())).collect();
    holes.extend(weight_holes(kind));
    holes.extend(row_source_holes(moe));
    holes.extend(Unrolled::new(tm, tn).holes());
    fill(TEMPLATE, &holes)
}

/// The generated parts that write every accumulator and operand as a named scalar.
struct Unrolled {
    declare_acc: String,
    declare_sum: String,
    operands: String,
    multiply: String,
    scales: String,
    scale: String,
    store: String,
}

impl Unrolled {
    fn new(tm: u32, tn: u32) -> Self {
        let mut unrolled = Self {
            declare_acc: String::new(),
            declare_sum: String::new(),
            operands: String::new(),
            multiply: String::new(),
            scales: String::new(),
            scale: String::new(),
            store: String::new(),
        };
        for i in 0..tm {
            for j in 0..tn {
                unrolled.cell(tm, tn, i, j);
            }
        }
        unrolled.operands_and_scales(tm, tn);
        unrolled
    }

    /// The accumulator `(i, j)`: its declarations, products, scaling and store.
    fn cell(&mut self, tm: u32, tn: u32, i: u32, j: u32) {
        self.declare_acc += &format!("    var acc_{i}_{j} = 0.0;\n");
        self.declare_sum += &format!("        var s_{i}_{j} = 0;\n");
        self.multiply += &format!("            s_{i}_{j} += dot4I8Packed(a{i}, b{j});\n");
        self.scale += &format!("        acc_{i}_{j} += f32(s_{i}_{j}) * (sa{i} * sw{j});\n");
        self.store += &store_cell(tm, tn, i, j);
    }

    /// The operand reads of one step and the scale reads of one block.
    fn operands_and_scales(&mut self, tm: u32, tn: u32) {
        for i in 0..tm {
            self.operands += &format!("            let a{i} = tile_a[(sub * 8u + kk) * BM + {i}u * 8u + ty];\n");
        }
        for j in 0..tn {
            self.operands += &format!("            let b{j} = tile_b[(sub * 8u + kk) * BN + {j}u * 8u + tx];\n");
        }
        for i in 0..tm {
            self.scales += &format!("        let sa{i} = sa_tile[sub * BM + ty * {tm}u + {i}u];\n");
        }
        for j in 0..tn {
            self.scales += &format!("        let sw{j} = sw_tile[sub * BN + tx * {tn}u + {j}u];\n");
        }
    }

    fn holes(self) -> [(&'static str, String); 7] {
        [
            ("declare_acc", self.declare_acc),
            ("declare_sum", self.declare_sum),
            ("operands", self.operands),
            ("multiply", self.multiply),
            ("scales", self.scales),
            ("scale", self.scale),
            ("store", self.store),
        ]
    }
}

/// The guarded store of accumulator `(i, j)`, with the optional bias and the optional add to the existing output.
fn store_cell(tm: u32, tn: u32, i: u32, j: u32) -> String {
    format!(
        concat!(
            "    {{ let r = row0 + ty * {tm}u + {i}u; let cc = col0 + tx * {tn}u + {j}u; ",
            "if (r < rows_valid && cc < dims.n) {{ var v = acc_{i}_{j}; ",
            "if ((dims.flags & 1u) != 0u) {{ v += bias[wbase + cc]; }} ",
            "if ((dims.flags & 2u) != 0u) {{ v += c[(out_base + r) * dims.n + cc]; }} ",
            "c[(out_base + r) * dims.n + cc] = v; }} }}\n"
        ),
        tm = tm,
        tn = tn,
        i = i,
        j = j,
    )
}

/// The word of the weight tile to read (`weight_word`) and the statement that stores the block scale
/// (`weight_scale`), for the weight format.
fn weight_holes(kind: WeightKind) -> [(&'static str, String); 2] {
    let (word, scale) = match kind {
        // eight int8 words per block, read as they are; the scale is a half float, two per word
        WeightKind::Q8_0 => (
            "wq[(wbase + col0 + r) * dims.nb * 8u + kb * 8u + w]",
            concat!(
                "let s = (wbase + col0 + r) * dims.nb + kb; let word = ws[s / 2u]; ",
                "let pair = unpack2x16float(word); ",
                "sw_tile[sub * BN + r] = select(pair.x, pair.y, (s & 1u) == 1u);"
            ),
        ),
        // output word w: elements 4w..4w+3; words 0..3 take the low nibbles of nibble word w, words
        // 4..7 the high nibbles of nibble word w - 4
        WeightKind::Mxfp4 => (
            "decode_mxfp4(wq[((wbase + col0 + r) * dims.nb + kb) * 4u + (w & 3u)], w >= 4u)",
            concat!(
                "let s = (wbase + col0 + r) * dims.nb + kb; ",
                "let e = (ws[s / 4u] >> (8u * (s & 3u))) & 255u; ",
                "sw_tile[sub * BN + r] = bitcast<f32>(select(0x00200000u << e, (e - 1u) << 23u, e >= 2u));"
            ),
        ),
    };
    [("weight_word", word.to_owned()), ("weight_scale", scale.to_owned())]
}

/// Plain products tile the activation rows by workgroup row. The grouped (mixture-of-experts) variant
/// takes its tile from a table: the expert, the first compact row and the row count; the weight rows
/// start at `expert * n`, the activation row of compact row `i` is `rowmap[i]` (or `i` itself when
/// flag 4 is clear), and the output is the compact `[entries][n]` array.
fn row_source_holes(moe: bool) -> [(&'static str, String); 3] {
    let (extra_bindings, setup, a_row) = if moe {
        (
            concat!(
                "@group(0) @binding(7) var<storage, read> tiles: array<u32>;\n",
                "@group(0) @binding(8) var<storage, read> rowmap: array<u32>;"
            ),
            concat!(
                "    let tile_at = wid.y * 4u;\n    let expert = tiles[tile_at];\n",
                "    let start = tiles[tile_at + 1u];\n    let rows_valid = tiles[tile_at + 2u];\n",
                "    let row0 = 0u;\n    let wbase = expert * dims.n;\n    let out_base = start;"
            ),
            "select(start + r, rowmap[start + r], (dims.flags & 4u) != 0u)",
        )
    } else {
        (
            "",
            "    let row0 = wid.y * BM;\n    let rows_valid = dims.m;\n    let wbase = 0u;\n    let out_base = 0u;",
            "(row0 + r)",
        )
    };
    [
        ("extra_bindings", extra_bindings.to_owned()),
        ("setup", setup.to_owned()),
        ("a_row", a_row.to_owned()),
    ]
}

/// `template` with every `{name}` that names a hole replaced by its text; any other brace is WGSL and stays.
fn fill(template: &str, holes: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(template.len() * 2);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let tail = &rest[open + 1..];
        match hole_at(tail, holes) {
            Some((close, text)) => {
                out.push_str(text);
                rest = &tail[close + 1..];
            }
            None => {
                out.push('{');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The hole whose `name}` starts `tail`: the offset of its closing brace and its text.
fn hole_at<'a>(tail: &str, holes: &'a [(&str, String)]) -> Option<(usize, &'a str)> {
    let close = tail.find('}')?;
    let (_, text) = holes.iter().find(|(name, _)| *name == &tail[..close])?;
    Some((close, text.as_str()))
}

/// A kernel source with the shared helper functions in front.
pub fn with_helpers(source: &str) -> String {
    format!("{F16_ROUND}{source}")
}
