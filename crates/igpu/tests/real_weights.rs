//! The GPU matrix products on tensors of the real gpt-oss-20b file (Q8_0 attention weights, MXFP4 expert
//! weights), checked like `gemm.rs`. Needs `LELEKA_GPTOSS_GGUF=<path to gpt-oss-20b-MXFP4.gguf>`; skipped
//! otherwise (the model is not in the repository).

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_cpu_sys::simd::{e8m0_half, f16_to_f32};
use leleka_gguf::Gguf;
use leleka_igpu::{Gpu, WeightKind};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// The exact value (and the sum of the term magnitudes) of one output: the integer block sums combined with
/// the block scales in f64.
fn exact_output(
    d: &Dispatch,
    kind: WeightKind,
    arow: &[u8],
    wrow: &[u8],
    sums: &mut [i32],
) -> (f64, f64) {
    match kind {
        WeightKind::Q8_0 => d.q8_0_q8_0_block_sums(wrow, arow, sums).unwrap(),
        WeightKind::Mxfp4 => d.mxfp4_q8_0_block_sums(wrow, arow, sums).unwrap(),
    }
    let (mut exact, mut magnitude) = (0f64, 0f64);
    for b in 0..sums.len() {
        let sa = f64::from(f16_to_f32(u16::from_le_bytes([
            arow[b * 34],
            arow[b * 34 + 1],
        ])));
        let sw = match kind {
            WeightKind::Q8_0 => f64::from(f16_to_f32(u16::from_le_bytes([
                wrow[b * 34],
                wrow[b * 34 + 1],
            ]))),
            WeightKind::Mxfp4 => f64::from(e8m0_half(wrow[b * 17])),
        };
        let term = f64::from(sums[b]) * sa * sw;
        exact += term;
        magnitude += term.abs();
    }
    (exact, magnitude)
}

/// `m` rows of pseudo-random activations of `blocks` blocks, quantized to Q8_0.
fn random_activations(d: &Dispatch, m: usize, blocks: usize) -> Vec<u8> {
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let x: Vec<f32> = (0..m * blocks * 32)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
        })
        .collect();
    let mut a = vec![0u8; m * blocks * 34];
    d.quantize_q8_0(&x, &mut a).unwrap();
    a
}

/// The raw bytes of a weight matrix of `rows` rows, with the block kind they are in.
struct WeightBytes<'a> {
    kind: WeightKind,
    bytes: &'a [u8],
    rows: usize,
}

fn compare(gpu: &Gpu, matrix: WeightBytes, m: usize, label: &str) {
    let WeightBytes { kind, bytes: weights, rows } = matrix;
    let blocks = 90;
    let block_bytes = if kind == WeightKind::Q8_0 { 34 } else { 17 };
    assert_eq!(weights.len(), rows * blocks * block_bytes, "{label}");
    let d = Dispatch::best();
    let a = random_activations(&d, m, blocks);
    let wm = gpu.upload_matrix(kind, rows, blocks * 32, weights).unwrap();
    let am = gpu.upload_activations(m, blocks * 32, &a).unwrap();
    let got = gpu.matmul(&wm, &am).unwrap();
    let mut sums = vec![0i32; blocks];
    let mut worst = 0f64;
    // every activation row against a spread of weight rows (all rows would take minutes on one core)
    for i in 0..m {
        let arow = &a[i * blocks * 34..(i + 1) * blocks * 34];
        for j in (0..rows).step_by(7).chain([rows - 1]) {
            let wrow = &weights[j * blocks * block_bytes..(j + 1) * blocks * block_bytes];
            let (exact, magnitude) = exact_output(&d, kind, arow, wrow, &mut sums);
            let tolerance = magnitude * (blocks as f64 + 8.0) * 2f64.powi(-23);
            let error = (f64::from(got[i * rows + j]) - exact).abs();
            worst = worst.max(error / tolerance.max(1e-30));
            assert!(
                error <= tolerance.max(1e-30),
                "{label} ({i},{j}): gpu {} vs exact {exact}",
                got[i * rows + j]
            );
        }
    }
    eprintln!("{label}: {m} x {rows} x 2880 ok, worst error {worst:.2} of the tolerance");
}

fn open_model(path: &Path) -> (Gguf, Mapping) {
    let size = std::fs::metadata(path).unwrap().len();
    let gguf = Gguf::read(BufReader::new(File::open(path).unwrap()), size).unwrap();
    (gguf, Mapping::open(path).unwrap())
}

/// One expert (2880 rows of 2880) of a stacked MXFP4 tensor.
fn compare_expert(gpu: &Gpu, all: &[u8], index: usize, m: usize, label: &str) {
    let expert = 2880 * 90 * 17;
    let weights = &all[index * expert..(index + 1) * expert];
    let matrix = WeightBytes { kind: WeightKind::Mxfp4, bytes: weights, rows: 2880 };
    compare(gpu, matrix, m, label);
}

#[test]
fn real_attention_and_expert_weights_match_the_cpu_kernels() {
    let Some(path) = std::env::var_os("LELEKA_GPTOSS_GGUF") else {
        eprintln!("skipped: set LELEKA_GPTOSS_GGUF to the gpt-oss-20b GGUF to run this test");
        return;
    };
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipped: no GPU");
        return;
    };
    let (gguf, map) = open_model(Path::new(&path));
    let bytes = map.as_bytes();
    let tensor = |name: &str| {
        let t = gguf.tensor(name).unwrap_or_else(|| panic!("tensor {name}"));
        let start = gguf.absolute_offset(t) as usize;
        (&bytes[start..start + t.bytes as usize], t.dims.clone())
    };
    // attention query projection of layer 3 (Q8_0): 4096 rows of 2880
    let (q, dims) = tensor("blk.3.attn_q.weight");
    assert_eq!(dims, vec![2880, 4096]);
    let matrix = WeightBytes { kind: WeightKind::Q8_0, bytes: q, rows: 4096 };
    compare(&gpu, matrix, 37, "blk.3.attn_q (Q8_0)");
    // one expert's gate and up projections of layer 5 (MXFP4): 2880 rows of 2880 each
    let (gate, dims) = tensor("blk.5.ffn_gate_exps.weight");
    assert_eq!(dims, vec![2880, 2880, 32]);
    compare_expert(&gpu, gate, 11, 29, "blk.5.ffn_gate_exps[11] (MXFP4)");
    // the last layer's down projection, last expert
    let (down, _) = tensor("blk.23.ffn_down_exps.weight");
    compare_expert(&gpu, down, 31, 8, "blk.23.ffn_down_exps[31] (MXFP4)");
}
