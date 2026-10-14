//! Locate where the GPU and CPU first diverge: the first layer's norm, quantization and K projection for a
//! few tokens, stage by stage.
//!
//! Run: `cargo run --release -p leleka-gptoss-igpu --example layer0_probe -- <model.gguf>`

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Kind, Model, ops};
use leleka_igpu::{Gpu, WeightKind};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let path = Path::new(&path);
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(path).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let d = Dispatch::from_env().expect("kernel level");
    let model = Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        d,
        4,
    )
    .expect("load model");
    let c = &model.config;
    let e = c.n_embd;
    let tokens = [1000u32, 5000, 20000, 41234, 777, 13, 99999, 55555];
    let m = tokens.len();
    let lv = model.layer_view(0);
    let mut x = vec![0.0f32; m * e];
    for (t, row) in x.chunks_exact_mut(e).enumerate() {
        model.embed(tokens[t], row).unwrap();
    }
    // CPU stages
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
    // GPU stages
    let gpu = Gpu::new().expect("gpu");
    let xb = gpu.buf_f32(&x);
    let wb = gpu.buf_f32(lv.attn_norm);
    let hb = gpu.zeros(m * e);
    let act = gpu.new_activations(m, e).unwrap();
    let wkm = gpu
        .upload_matrix(WeightKind::Q8_0, wk.rows, wk.cols, wk.data)
        .unwrap();
    let bias = gpu.buf_f32(lv.bk);
    let kb = gpu.zeros(m * wk.rows);
    let mut rec = gpu.recorder();
    rec.rmsnorm_quant(&xb, &wb, c.rms_eps, m, e, &hb, &act)
        .unwrap();
    rec.matmul(&wkm, &act, &kb, Some(&bias), false).unwrap();
    rec.submit().unwrap();
    let gh = gpu.read_f32(&hb).unwrap();
    let (words, scales) = gpu.read_activations(&act).unwrap();
    let gk = gpu.read_f32(&kb).unwrap();

    let rel = |a: &[f32], b: &[f32]| {
        let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            num += (x - y) * (x - y);
            den += x * x;
            max = max.max((x - y).abs());
        }
        ((num / den).sqrt(), max)
    };
    println!(
        "norm output: relative rms {:.2e}, max abs {:.2e}",
        rel(&h, &gh).0,
        rel(&h, &gh).1
    );
    let (mut flips, mut scale_diff, mut worst) = (0usize, 0usize, 0i32);
    for b in 0..m * e / 32 {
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
        "quantized: {flips} of {} values differ (worst {worst}), {scale_diff} of {} scales differ",
        m * e,
        m * e / 32
    );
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
