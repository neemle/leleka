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

const BLOCKS: usize = 90;

fn weight_block_bytes(kind: WeightKind) -> usize {
    if kind == WeightKind::Q8_0 { 34 } else { 17 }
}

fn draw_activations(m: usize) -> Vec<f32> {
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    (0..m * BLOCKS * 32)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
        })
        .collect()
}

fn run_gpu_matmul(
    gpu: &Gpu,
    kind: WeightKind,
    weights: &[u8],
    rows: usize,
    a: &[u8],
    m: usize,
) -> Vec<f32> {
    let wm = gpu.upload_matrix(kind, rows, BLOCKS * 32, weights).unwrap();
    let am = gpu.upload_activations(m, BLOCKS * 32, a).unwrap();
    gpu.matmul(&wm, &am).unwrap()
}

fn half_scale(row: &[u8], b: usize) -> f64 {
    f64::from(f16_to_f32(u16::from_le_bytes([
        row[b * 34],
        row[b * 34 + 1],
    ])))
}

fn weight_scale(kind: WeightKind, wrow: &[u8], b: usize) -> f64 {
    match kind {
        WeightKind::Q8_0 => half_scale(wrow, b),
        WeightKind::Mxfp4 => f64::from(e8m0_half(wrow[b * 17])),
    }
}

/// Exact value of one output and the sum of the absolute terms, from the CPU integer block sums.
fn reference_output(d: &Dispatch, kind: WeightKind, wrow: &[u8], arow: &[u8]) -> (f64, f64) {
    let mut sums = vec![0i32; BLOCKS];
    match kind {
        WeightKind::Q8_0 => d.q8_0_q8_0_block_sums(wrow, arow, &mut sums).unwrap(),
        WeightKind::Mxfp4 => d.mxfp4_q8_0_block_sums(wrow, arow, &mut sums).unwrap(),
    }
    let (mut exact, mut magnitude) = (0f64, 0f64);
    for (b, sum) in sums.iter().enumerate() {
        let term = f64::from(*sum) * half_scale(arow, b) * weight_scale(kind, wrow, b);
        exact += term;
        magnitude += term.abs();
    }
    (exact, magnitude)
}

/// Assert one output is within the float32 accumulation bound; returns the error as a share of the tolerance.
fn compare_output(
    label: &str,
    at: (usize, usize),
    gpu_value: f32,
    exact: f64,
    magnitude: f64,
) -> f64 {
    let tolerance = (magnitude * (BLOCKS as f64 + 8.0) * 2f64.powi(-23)).max(1e-30);
    let error = (f64::from(gpu_value) - exact).abs();
    let (i, j) = at;
    assert!(
        error <= tolerance,
        "{label} ({i},{j}): gpu {gpu_value} vs exact {exact}"
    );
    error / tolerance
}

fn compare(gpu: &Gpu, kind: WeightKind, weights: &[u8], rows: usize, m: usize, label: &str) {
    let block_bytes = weight_block_bytes(kind);
    assert_eq!(weights.len(), rows * BLOCKS * block_bytes, "{label}");
    let d = Dispatch::best();
    let x = draw_activations(m);
    let mut a = vec![0u8; m * BLOCKS * 34];
    d.quantize_q8_0(&x, &mut a).unwrap();
    let got = run_gpu_matmul(gpu, kind, weights, rows, &a, m);
    let mut worst = 0f64;
    // every activation row against a spread of weight rows (all rows would take minutes on one core)
    for i in 0..m {
        let arow = &a[i * BLOCKS * 34..(i + 1) * BLOCKS * 34];
        for j in (0..rows).step_by(7).chain([rows - 1]) {
            let wrow = &weights[j * BLOCKS * block_bytes..(j + 1) * BLOCKS * block_bytes];
            let (exact, magnitude) = reference_output(&d, kind, wrow, arow);
            worst = worst.max(compare_output(
                label,
                (i, j),
                got[i * rows + j],
                exact,
                magnitude,
            ));
        }
    }
    eprintln!(
        "{label}: {m} x {rows} x 2880 ok, worst error {:.2} of the tolerance",
        worst
    );
}

/// The gpt-oss file: its metadata and the mapping of its bytes.
struct Model {
    gguf: Gguf,
    map: Mapping,
}

impl Model {
    fn open(path: &Path) -> Model {
        let size = std::fs::metadata(path).unwrap().len();
        let gguf = Gguf::read(BufReader::new(File::open(path).unwrap()), size).unwrap();
        let map = Mapping::open(path).unwrap();
        Model { gguf, map }
    }

    fn tensor(&self, name: &str) -> (&[u8], Vec<u64>) {
        let t = self
            .gguf
            .tensor(name)
            .unwrap_or_else(|| panic!("tensor {name}"));
        let start = self.gguf.absolute_offset(t) as usize;
        (
            &self.map.as_bytes()[start..start + t.bytes as usize],
            t.dims.clone(),
        )
    }
}

const EXPERT_BYTES: usize = 2880 * 90 * 17;

/// Attention query projection of layer 3 (Q8_0): 4096 rows of 2880.
fn compare_attention_query(gpu: &Gpu, model: &Model) {
    let (q, dims) = model.tensor("blk.3.attn_q.weight");
    assert_eq!(dims, vec![2880, 4096]);
    compare(gpu, WeightKind::Q8_0, q, 4096, 37, "blk.3.attn_q (Q8_0)");
}

/// One expert's gate and up projections of layer 5 (MXFP4): 2880 rows of 2880 each.
fn compare_expert_gate(gpu: &Gpu, model: &Model) {
    let (gate, dims) = model.tensor("blk.5.ffn_gate_exps.weight");
    assert_eq!(dims, vec![2880, 2880, 32]);
    let expert = &gate[11 * EXPERT_BYTES..12 * EXPERT_BYTES];
    compare(
        gpu,
        WeightKind::Mxfp4,
        expert,
        2880,
        29,
        "blk.5.ffn_gate_exps[11] (MXFP4)",
    );
}

/// The last layer's down projection, last expert.
fn compare_expert_down(gpu: &Gpu, model: &Model) {
    let (down, _) = model.tensor("blk.23.ffn_down_exps.weight");
    let expert = &down[31 * EXPERT_BYTES..32 * EXPERT_BYTES];
    compare(
        gpu,
        WeightKind::Mxfp4,
        expert,
        2880,
        8,
        "blk.23.ffn_down_exps[31] (MXFP4)",
    );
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
    let model = Model::open(Path::new(&path));
    compare_attention_query(&gpu, &model);
    compare_expert_gate(&gpu, &model);
    compare_expert_down(&gpu, &model);
}
