//! CPU reference of one Qwen4-35B MoE layer, for the self-consistency diagnostics of the smoke.
//!
//! The decode window leaves the MoE buffers of its last layer in the arena (`LELEKA_TRACE_RESIDUAL=<dir>` writes them
//! as `a_win<seq>_<name>.bin`: `mixed`, `ids`, `w`, `parts`, `shared`, `bo`). This test recomputes that layer from the
//! GGUF on the CPU with the repo's pinned host decoders (float weights, float activations) and prints how far each
//! GPU buffer is from it.
//!
//! * `LELEKA_Q4_REF_GGUF`   the shard that holds the layer's tensors;
//! * `LELEKA_Q4_REF_DUMP`   the directory of the dumps, `LELEKA_Q4_REF_SEQ` the window number (default 0);
//! * `LELEKA_Q4_REF_LAYER`  the layer the arena holds (default 39, the last of the trunk).
use leleka_native_cpu_expert::{rust_dequant::dequantize, rust_ggml::Kind};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

struct Tensor {
    kind_id: u32,
    dims: Vec<u64>,
    offset: u64,
}

struct Gguf {
    file: File,
    tensors: HashMap<String, Tensor>,
}

fn u32_of(file: &mut File) -> u32 {
    let mut b = [0u8; 4];
    file.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}
fn u64_of(file: &mut File) -> u64 {
    let mut b = [0u8; 8];
    file.read_exact(&mut b).unwrap();
    u64::from_le_bytes(b)
}
fn string_of(file: &mut File) -> String {
    let n = u64_of(file) as usize;
    let mut b = vec![0u8; n];
    file.read_exact(&mut b).unwrap();
    String::from_utf8_lossy(&b).into_owned()
}
/// Skips one metadata value of type `t`; returns it as u64 when it is an unsigned integer.
fn skip_value(file: &mut File, t: u32) -> u64 {
    match t {
        0 | 1 | 7 => {
            file.seek(SeekFrom::Current(1)).unwrap();
        }
        2 | 3 => {
            file.seek(SeekFrom::Current(2)).unwrap();
        }
        4 | 5 | 6 => return u64::from(u32_of(file)),
        8 => {
            string_of(file);
        }
        9 => {
            let element = u32_of(file);
            let n = u64_of(file);
            for _ in 0..n {
                skip_value(file, element);
            }
        }
        10..=12 => return u64_of(file),
        _ => panic!("unknown metadata type {t}"),
    }
    0
}

impl Gguf {
    fn open(path: &str) -> Self {
        let mut file = File::open(path).unwrap();
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"GGUF");
        let _version = u32_of(&mut file);
        let (tensor_count, kv_count) = (u64_of(&mut file), u64_of(&mut file));
        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let key = string_of(&mut file);
            let t = u32_of(&mut file);
            let value = skip_value(&mut file, t);
            if key == "general.alignment" {
                alignment = value;
            }
        }
        let mut infos = Vec::new();
        for _ in 0..tensor_count {
            let name = string_of(&mut file);
            let n_dims = u32_of(&mut file);
            let dims: Vec<u64> = (0..n_dims).map(|_| u64_of(&mut file)).collect();
            let kind_id = u32_of(&mut file);
            let offset = u64_of(&mut file);
            infos.push((name, Tensor { kind_id, dims, offset }));
        }
        let here = file.stream_position().unwrap();
        let data = here.div_ceil(alignment) * alignment;
        let tensors = infos
            .into_iter()
            .map(|(name, mut t)| {
                t.offset += data;
                (name, t)
            })
            .collect();
        Self { file, tensors }
    }

    fn kind(&self, name: &str) -> Kind {
        match self.tensors[name].kind_id {
            0 => Kind::F32,
            8 => Kind::Q8Zero,
            12 => Kind::Q4K,
            16 => Kind::Iq2Xxs,
            17 => Kind::Iq2Xs,
            18 => Kind::Iq3Xxs,
            21 => Kind::Iq3S,
            22 => Kind::Iq2S,
            23 => Kind::Iq4Xs,
            29 => Kind::Iq1M,
            30 => Kind::Bf16,
            other => panic!("{name}: type {other} has no host decoder here"),
        }
    }

    /// `rows x cols` floats of tensor `name` starting at row `first_row` (an expert is `rows` consecutive rows).
    fn rows(&mut self, name: &str, first_row: usize, rows: usize) -> Vec<f32> {
        let kind = self.kind(name);
        let (offset, cols) = (self.tensors[name].offset, self.tensors[name].dims[0] as usize);
        let row_bytes = kind.row_bytes(cols).unwrap();
        let mut raw = vec![0u8; rows * row_bytes];
        self.file.seek(SeekFrom::Start(offset + (first_row * row_bytes) as u64)).unwrap();
        self.file.read_exact(&mut raw).unwrap();
        let mut out = vec![0f32; rows * cols];
        if matches!(kind, Kind::F32) {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        } else {
            dequantize(kind, &raw, &mut out).unwrap();
        }
        out
    }
}

fn floats(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn ints(path: &std::path::Path) -> Vec<i32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
/// `matrix` is `rows x cols`; `y[r] = sum_c matrix[r][c] * x[c]`.
fn matvec(matrix: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    matrix.chunks_exact(cols).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn compare(label: &str, gpu: &[f32], reference: &[f32]) {
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    let diff = gpu.iter().zip(reference).map(|(a, b)| f64::from(a - b) * f64::from(a - b)).sum::<f64>().sqrt();
    let dot: f64 = gpu.iter().zip(reference).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let (ng, nr) = (norm(gpu), norm(reference));
    eprintln!(
        "REF {label}: relL2 {:.5} cosine {:.5} |gpu| {ng:.4} |ref| {nr:.4}",
        diff / nr.max(1e-30),
        dot / (ng * nr).max(1e-30)
    );
}

/// Q8_0 as the activation quantizer of both paths writes it: blocks of 32, `d = amax / 127` in f32, the integers
/// divide by that f32 `d` (round half to even), the value read back is `q * f16(d)`.
fn q8_roundtrip(values: &[f32]) -> Vec<f32> {
    let f16 = |v: f32| half_round(v);
    values
        .chunks(32)
        .flat_map(|block| {
            let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let stored = f16(d);
            block.iter().map(move |v| if d == 0.0 { 0.0 } else { (f64::from(*v) / f64::from(d)).round_ties_even().clamp(-128.0, 127.0) as f32 * stored }).collect::<Vec<_>>()
        })
        .collect()
}
/// `v` rounded to the nearest f16 and back (finite values in the range the scales take).
fn half_round(v: f32) -> f32 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let exponent = v.abs().log2().floor().max(-14.0);
    let step = (exponent - 10.0).exp2();
    (f64::from(v) / f64::from(step)).round_ties_even() as f32 * step
}
/// The routed experts (as the GPU routed them, `ids`/`w`) and the gated shared expert of a layer from the GGUF, with the
/// activation of gate/up (`quantize_x`) and of down (`quantize_h`) optionally rounded through Q8_0.
fn moe_variant(g: &mut Gguf, layer: usize, x: &[f32], (ids, w): (&[i32], &[f32]), quantize: (bool, bool, bool)) -> Vec<f32> {
    let (n, ff) = (2048usize, 512usize);
    let t = |role: &str| format!("blk.{layer}.{role}.weight");
    let expert = |g: &mut Gguf, gate_role: &str, up_role: &str, down_role: &str, first: usize, first_down: usize, q: (bool, bool)| {
        let xin = if q.0 { q8_roundtrip(x) } else { x.to_vec() };
        let gate = g.rows(&t(gate_role), first, ff);
        let up = g.rows(&t(up_role), first, ff);
        let down = g.rows(&t(down_role), first_down, n);
        let (gv, uv) = (matvec(&gate, n, &xin), matvec(&up, n, &xin));
        let h: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
        let h = if q.1 { q8_roundtrip(&h) } else { h };
        matvec(&down, ff, &h)
    };
    let mut total = vec![0f32; n];
    for (rank, &e) in ids.iter().enumerate() {
        let e = e as usize;
        let out = expert(g, "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", e * ff, e * n, (quantize.0, quantize.1));
        for (r, o) in total.iter_mut().zip(&out) {
            *r += w[rank] * o;
        }
    }
    let raw = expert(g, "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", 0, 0, (quantize.2, quantize.2));
    let scalar = g.rows(&t("ffn_gate_inp_shexp"), 0, 1);
    let s: f32 = scalar.iter().zip(x).map(|(a, b)| a * b).sum();
    let gate_value = 1.0 / (1.0 + (-s).exp());
    for (r, o) in total.iter_mut().zip(&raw) {
        *r += gate_value * o;
    }
    total
}
fn report_variants(g: &mut Gguf, layer: usize, x: &[f32], routing: (&[i32], &[f32]), bo: &[f32]) {
    let variants = [
        ("float", (false, false, false)),
        ("routed Q8 x and h, shared float", (true, true, false)),
        ("routed and shared Q8 x and h", (true, true, true)),
    ];
    for (label, quantize) in variants {
        let total = moe_variant(g, layer, x, routing, quantize);
        compare(&format!("VARIANT {label} vs bo"), bo, &total);
    }
}

fn bf16s(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
        .collect()
}

/// The prefill's tap of one layer (`LELEKA_Q4_MOE_TAP`, file prefix `m<layer>-`), row 0, against the CPU reference.
#[test]
#[ignore = "reads a GGUF shard and the dumps of a prefill chunk"]
fn qwen4_moe_layer_reference_prefill() {
    let path = std::env::var("LELEKA_Q4_REF_GGUF").expect("LELEKA_Q4_REF_GGUF");
    let dump = std::path::PathBuf::from(std::env::var("LELEKA_Q4_REF_DUMP").expect("LELEKA_Q4_REF_DUMP"));
    let layer: usize = std::env::var("LELEKA_Q4_REF_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(39);
    let m = |name: &str| dump.join(format!("m{layer}-{name}.bin"));
    let (n, ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
    // the F32 FFN input the grouped MMQ quantizes from; the BF16 high/low images only when that tap is absent
    let mut x;
    if m("mixed").exists() {
        x = floats(&m("mixed"));
    } else {
        x = bf16s(&m("mixedhigh"));
        if m("mixedlow").exists() {
            x.iter_mut().zip(bf16s(&m("mixedlow"))).for_each(|(h, l)| *h += l);
        }
    }
    let (ids, w) = (ints(&m("ids")), floats(&m("w")));
    let (dm, slot, shared, sg, bo) =
        (floats(&m("dm")), ints(&m("slot")), floats(&m("shared")), floats(&m("sg")), floats(&m("bo")));
    let mut g = Gguf::open(&path);
    let t = |role: &str| format!("blk.{layer}.{role}.weight");

    let router = g.rows(&t("ffn_gate_inp"), 0, experts);
    let logits = matvec(&router, n, &x);
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|&p, &q| logits[q].total_cmp(&logits[p]));
    let top: Vec<usize> = order[..used].to_vec();
    let peak = logits[top[0]];
    let sum: f32 = top.iter().map(|&e| (logits[e] - peak).exp()).sum();
    let weights: Vec<f32> = top.iter().map(|&e| (logits[e] - peak).exp() / sum).collect();
    eprintln!("REFP layer {layer}: gpu ids {ids:?}");
    eprintln!("REFP layer {layer}: ref ids {top:?}");
    eprintln!("REFP layer {layer}: gpu w {w:.4?}");
    eprintln!("REFP layer {layer}: ref w {weights:.4?}");
    eprintln!("REFP slot rows {slot:?}");

    let mut routed = vec![0f32; n];
    for (rank, &e) in ids.iter().enumerate() {
        let e = e as usize;
        let gate = g.rows(&t("ffn_gate_exps"), e * ff, ff);
        let up = g.rows(&t("ffn_up_exps"), e * ff, ff);
        let down = g.rows(&t("ffn_down_exps"), e * n, n);
        let (gv, uv) = (matvec(&gate, n, &x), matvec(&up, n, &x));
        let h: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
        let out = matvec(&down, ff, &h);
        let row = slot[rank] as usize;
        if let (true, true) = (m("gu").exists(), m("h").exists()) {
            let gu = floats(&m("gu"));
            let hh = floats(&m("h"));
            compare(&format!("rank {rank} gate vs GU[{row}][..ff]"), &gu[row * 2 * ff..row * 2 * ff + ff], &gv);
            compare(&format!("rank {rank} up   vs GU[{row}][ff..]"), &gu[row * 2 * ff + ff..(row + 1) * 2 * ff], &uv);
            compare(&format!("rank {rank} h    vs H[{row}]"), &hh[row * ff..(row + 1) * ff], &h);
            // the same gate/up from an activation rounded through Q8_0 (what the decode path does)
            let xq = q8_roundtrip(&x);
            compare(&format!("rank {rank} gate(Q8 x) vs GU[{row}][..ff]"), &gu[row * 2 * ff..row * 2 * ff + ff], &matvec(&gate, n, &xq));
            compare(&format!("rank {rank} up  (Q8 x) vs GU[{row}][ff..]"), &gu[row * 2 * ff + ff..(row + 1) * 2 * ff], &matvec(&up, n, &xq));
        }
        compare(&format!("expert rank {rank} (id {e}) vs Dm[{row}]"), &dm[row * n..(row + 1) * n], &out);
        // every Dm row against this expert, in case the slot map is not what the combine reads
        let cosines: Vec<String> = (0..used)
            .map(|r| {
                let d = &dm[r * n..(r + 1) * n];
                let dot: f64 = d.iter().zip(&out).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                let (na, nb) = (
                    d.iter().map(|a| f64::from(*a) * f64::from(*a)).sum::<f64>().sqrt(),
                    out.iter().map(|a| f64::from(*a) * f64::from(*a)).sum::<f64>().sqrt(),
                );
                format!("{:.3}", dot / (na * nb).max(1e-30))
            })
            .collect();
        eprintln!("REFP   cosine of expert {rank} with Dm rows 0..8: {cosines:?}");
        for (r, o) in routed.iter_mut().zip(&out) {
            *r += w[rank] * o;
        }
    }
    let gate = g.rows(&t("ffn_gate_shexp"), 0, ff);
    let up = g.rows(&t("ffn_up_shexp"), 0, ff);
    let down = g.rows(&t("ffn_down_shexp"), 0, n);
    let scalar = g.rows(&t("ffn_gate_inp_shexp"), 0, 1);
    let (gv, uv) = (matvec(&gate, n, &x), matvec(&up, n, &x));
    let h: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
    let raw = matvec(&down, ff, &h);
    let s: f32 = scalar.iter().zip(&x).map(|(a, b)| a * b).sum();
    let gate_value = 1.0 / (1.0 + (-s).exp());
    eprintln!("REFP shared: ref scalar logit {s:.4}, gpu sg {:.4}", sg[0]);
    compare("shared (unscaled) vs shared", &shared, &raw);
    let scaled: Vec<f32> = raw.iter().map(|v| v * gate_value).collect();
    let total: Vec<f32> = routed.iter().zip(&scaled).map(|(a, b)| a + b).collect();
    compare("routed + scaled shared vs bo", &bo, &total);
    compare("routed only vs bo", &bo, &routed);
    report_variants(&mut g, layer, &x, (&ids, &w), &bo);
}

#[test]
#[ignore = "reads a GGUF shard and the dumps of a decode window"]
fn qwen4_moe_layer_reference() {
    let path = std::env::var("LELEKA_Q4_REF_GGUF").expect("LELEKA_Q4_REF_GGUF");
    let dump = std::path::PathBuf::from(std::env::var("LELEKA_Q4_REF_DUMP").expect("LELEKA_Q4_REF_DUMP"));
    let seq: usize = std::env::var("LELEKA_Q4_REF_SEQ").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let layer: usize = std::env::var("LELEKA_Q4_REF_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(39);
    let a = |name: &str| dump.join(format!("a_win{seq:05}_{name}.bin"));
    let (n, ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
    let x = floats(&a("mixed"));
    let (ids, w) = (ints(&a("ids")), floats(&a("w")));
    let (parts, shared, bo) = (floats(&a("parts")), floats(&a("shared")), floats(&a("bo")));
    let mut g = Gguf::open(&path);
    let t = |role: &str| format!("blk.{layer}.{role}.weight");

    // the router: logits, the top eight, their softmax
    let router = g.rows(&t("ffn_gate_inp"), 0, experts);
    let logits = matvec(&router, n, &x);
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|&p, &q| logits[q].total_cmp(&logits[p]));
    let top: Vec<usize> = order[..used].to_vec();
    let peak = logits[top[0]];
    let sum: f32 = top.iter().map(|&e| (logits[e] - peak).exp()).sum();
    let weights: Vec<f32> = top.iter().map(|&e| (logits[e] - peak).exp() / sum).collect();
    eprintln!("REF layer {layer}: gpu ids {ids:?}");
    eprintln!("REF layer {layer}: ref ids {top:?}");
    eprintln!("REF layer {layer}: gpu w {w:.4?}");
    eprintln!("REF layer {layer}: ref w {weights:.4?}");

    // the routed experts, as the GPU routed them
    let mut routed = vec![0f32; n];
    for (rank, &e) in ids.iter().enumerate() {
        let e = e as usize;
        let gate = g.rows(&t("ffn_gate_exps"), e * ff, ff);
        let up = g.rows(&t("ffn_up_exps"), e * ff, ff);
        let down = g.rows(&t("ffn_down_exps"), e * n, n);
        let (gv, uv) = (matvec(&gate, n, &x), matvec(&up, n, &x));
        let h: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
        let out = matvec(&down, ff, &h);
        compare(&format!("expert rank {rank} (id {e}) vs parts"), &parts[rank * n..(rank + 1) * n], &out);
        for (r, o) in routed.iter_mut().zip(&out) {
            *r += w[rank] * o;
        }
    }

    // the shared expert
    let gate = g.rows(&t("ffn_gate_shexp"), 0, ff);
    let up = g.rows(&t("ffn_up_shexp"), 0, ff);
    let down = g.rows(&t("ffn_down_shexp"), 0, n);
    let scalar = g.rows(&t("ffn_gate_inp_shexp"), 0, 1);
    let (gv, uv) = (matvec(&gate, n, &x), matvec(&up, n, &x));
    let h: Vec<f32> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
    let raw = matvec(&down, ff, &h);
    let s: f32 = scalar.iter().zip(&x).map(|(a, b)| a * b).sum();
    let gate_value = 1.0 / (1.0 + (-s).exp());
    let scaled: Vec<f32> = raw.iter().map(|v| v * gate_value).collect();
    eprintln!("REF shared: scalar gate sigmoid({s:.4}) = {gate_value:.4}");
    compare("shared (scaled) vs shared", &shared, &scaled);
    compare("shared (unscaled) vs shared", &shared, &raw);

    // the layer output
    let total: Vec<f32> = routed.iter().zip(&scaled).map(|(a, b)| a + b).collect();
    compare("routed + shared vs bo", &bo, &total);
    compare("routed only vs bo", &bo, &routed);
    report_variants(&mut g, layer, &x, (&ids, &w), &bo);
}
