//! Locate where the GPU and CPU first diverge: the first layer's norm, quantization and K projection for a
//! few tokens, stage by stage.
//!
//! Run: `cargo run --release -p leleka-gptoss-igpu --example layer0_probe -- <model.gguf>`

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Kind, Model, ops};
use leleka_igpu::{Gpu, NormBufs, NormShape, Operands, ProductOutput, WeightKind};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// The CPU stages: normalised rows, their Q8_0 blocks and the K projection with its bias.
fn cpu_stages(model: &Model, d: Dispatch, x: &[f32], m: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let c = &model.config;
    let e = c.n_embd;
    let lv = model.layer_view(0);
    let mut h = vec![0.0f32; m * e];
    let mut q = vec![0u8; m * e / 32 * 34];
    for t in 0..m {
        ops::rms_norm(
            &x[t * e..(t + 1) * e],
            lv.attn_norm,
            c.rms_eps,
            &mut h[t * e..(t + 1) * e],
        );
    }
    d.quantize_q8_0(&h, &mut q).unwrap();
    let wk = &lv.wk;
    assert_eq!(wk.kind, Kind::Q8_0);
    let rb = wk.cols / 32 * 34;
    let mut cpu_k = vec![0.0f32; m * wk.rows];
    for t in 0..m {
        for r in 0..wk.rows {
            cpu_k[t * wk.rows + r] = d
                .dot_q8_0_q8_0(&wk.data[r * rb..(r + 1) * rb], &q[t * rb..(t + 1) * rb])
                .unwrap()
                + lv.bk[r];
        }
    }
    (h, q, cpu_k)
}

/// What the GPU stages left: the normalised rows, the quantized words and scales, and the K projection.
type GpuStages = (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>);

fn gpu_stages(model: &Model, x: &[f32], m: usize) -> GpuStages {
    let c = &model.config;
    let e = c.n_embd;
    let lv = model.layer_view(0);
    let wk = &lv.wk;
    let gpu = Gpu::new().expect("gpu");
    let xb = gpu.buf_f32(x);
    let wb = gpu.buf_f32(lv.attn_norm);
    let hb = gpu.zeros(m * e);
    let act = gpu.new_activations(m, e).unwrap();
    let wkm = gpu.upload_matrix(WeightKind::Q8_0, wk.rows, wk.cols, wk.data).unwrap();
    let bias = gpu.buf_f32(lv.bk);
    let kb = gpu.zeros(m * wk.rows);
    let mut rec = gpu.recorder();
    let norm = NormBufs { x: &xb, weight: &wb, normalized: &hb, act: &act };
    let shape = NormShape { epsilon: c.rms_eps, row_count: m, width: e };
    rec.rmsnorm_quant(norm, shape).unwrap();
    let io = ProductOutput { out: &kb, bias: Some(&bias) };
    rec.matmul(Operands { w: &wkm, a: &act }, io, false).unwrap();
    rec.submit().unwrap();
    let gh = gpu.read_f32(&hb).unwrap();
    let (words, scales) = gpu.read_activations(&act).unwrap();
    let gk = gpu.read_f32(&kb).unwrap();
    (gh, words, scales, gk)
}

/// Relative rms and largest absolute difference of two vectors.
fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        num += (x - y) * (x - y);
        den += x * x;
        max = max.max((x - y).abs());
    }
    ((num / den).sqrt(), max)
}

/// Quantized values and scales that differ between the CPU blocks `q` and the GPU words and scales.
fn compare_quantized(q: &[u8], (words, scales): (&[u32], &[f32]), values: usize) {
    let (mut flips, mut scale_diff, mut worst) = (0usize, 0usize, 0i32);
    for b in 0..values / 32 {
        let blk = &q[b * 34..(b + 1) * 34];
        let cs = f32::from_bits(0) + half(u16::from_le_bytes([blk[0], blk[1]]));
        if (scales[b] - cs).abs() > 0.0 {
            scale_diff += 1;
        }
        for i in 0..32 {
            let g = words[b * 8 + i / 4].to_le_bytes()[i % 4] as i8;
            let cq = blk[2 + i] as i8;
            let diff = (i32::from(g) - i32::from(cq)).abs();
            worst = worst.max(diff);
            flips += usize::from(diff != 0);
        }
    }
    println!(
        "quantized: {flips} of {values} values differ (worst {worst}), {scale_diff} of {} scales differ",
        values / 32
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let path = Path::new(&path);
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf =
        Gguf::read(BufReader::with_capacity(1 << 20, File::open(path).expect("open")), size).expect("valid GGUF");
    let d = Dispatch::from_env().expect("kernel level");
    let model = Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        d,
        4,
    )
    .expect("load model");
    let e = model.config.n_embd;
    let tokens = [1000u32, 5000, 20000, 41234, 777, 13, 99999, 55555];
    let m = tokens.len();
    let mut x = vec![0.0f32; m * e];
    for (t, row) in x.chunks_exact_mut(e).enumerate() {
        model.embed(tokens[t], row).unwrap();
    }
    let (h, q, cpu_k) = cpu_stages(&model, d, &x, m);
    let (gh, words, scales, gk) = gpu_stages(&model, &x, m);
    let (norm_rms, norm_max) = rel(&h, &gh);
    println!("norm output: relative rms {norm_rms:.2e}, max abs {norm_max:.2e}");
    compare_quantized(&q, (&words, &scales), m * e);
    let (r, max) = rel(&cpu_k, &gk);
    println!("K projection: relative rms {r:.2e}, max abs {max:.2e}");
}

fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}
