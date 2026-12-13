//! The grouped multiply of routed experts served from weight files, Q8_0 and trellis, against a CPU reference
//! (STRA-412): random experts of the Qwen4-35B shape and random activations. The reference multiplies the decoded
//! weights by the unquantized F32 activations, so the only difference allowed is the Q8 rounding of the activations;
//! a wrong block, scale or row layout shows as a relative error near 1.
//!
//! Run: `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored --nocapture grouped_multiply`
use super::*;
use leleka_model_format::qwen4exp::{
    ServedExpertForm, TRELLIS_BLOCK_BYTES, decode_trellis_block, trellis_levels, trellis_rows,
};

const HIDDEN: usize = 2048;
const FF: usize = 512;
const ROUTED: usize = 8;
const EXPERTS: usize = 20;
/// Token counts that leave a group's experts few rows each (the narrow tiles) and many (the widest, several tiles).
const TOKEN_COUNTS: [usize; 3] = [24, 96, 700];
/// Weights of one Q8_0 block and its bytes: an F16 scale, then the int8 codes.
const Q8_BLOCK: usize = 32;
/// Weights of one trellis block and its code bytes.
const TRELLIS_BLOCK: usize = 256;
const TRELLIS_CODES: usize = TRELLIS_BLOCK_BYTES - 2;

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// A normal F16 around 2^-8 with a random mantissa: its bits and its value.
    fn scale(&mut self) -> (u16, f32) {
        let mantissa = (self.next() % 1024) as u16;
        (0x1C00u16 | mantissa, (1.0 + f32::from(mantissa) / 1024.0) / 256.0)
    }
}

/// One random matrix: its served bytes and the values they stand for.
pub(crate) struct Matrix {
    pub(crate) bytes: Vec<u8>,
    values: Vec<f32>,
    columns: usize,
}

impl Matrix {
    pub(crate) fn random(rng: &mut Rng, form: ServedExpertForm, (rows, columns): (usize, usize)) -> Self {
        match form {
            ServedExpertForm::Q8 => Self::q8(rng, rows, columns),
            ServedExpertForm::Trellis => Self::trellis(rng, rows, columns),
        }
    }

    fn q8(rng: &mut Rng, rows: usize, columns: usize) -> Self {
        let mut bytes = Vec::new();
        let mut values = Vec::with_capacity(rows * columns);
        for _ in 0..rows * columns / Q8_BLOCK {
            let (bits, scale) = rng.scale();
            bytes.extend_from_slice(&bits.to_le_bytes());
            for _ in 0..Q8_BLOCK {
                let code = (rng.next() % 255) as i16 - 127;
                bytes.push(code as u8);
                values.push(f32::from(code) * scale);
            }
        }
        Self { bytes, values, columns }
    }

    /// Random codes and scales in the order of a stage file (all code blocks, then all scales), served in rows.
    fn trellis(rng: &mut Rng, rows: usize, columns: usize) -> Self {
        let blocks = rows * columns / TRELLIS_BLOCK;
        let mut stage: Vec<u8> = (0..blocks * TRELLIS_CODES).map(|_| (rng.next() >> 56) as u8).collect();
        let levels = trellis_levels();
        let mut values = Vec::with_capacity(rows * columns);
        let mut scales = Vec::with_capacity(blocks * 2);
        for codes in stage.chunks_exact(TRELLIS_CODES) {
            let (bits, scale) = rng.scale();
            let mut decoded = [0i8; TRELLIS_BLOCK];
            decode_trellis_block(codes, &levels, &mut decoded);
            values.extend(decoded.iter().map(|value| f32::from(*value) * scale));
            scales.extend_from_slice(&bits.to_le_bytes());
        }
        stage.extend(scales);
        let mut bytes = vec![0u8; stage.len()];
        trellis_rows(&stage, columns / TRELLIS_BLOCK, &mut bytes);
        Self { bytes, values, columns }
    }

    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        self.values.chunks_exact(self.columns).map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum()).collect()
    }
}

/// Gate, Up and Down of one expert.
struct Expert {
    matrices: [Matrix; 3],
    rows: Vec<u32>,
}

fn experts(rng: &mut Rng, form: ServedExpertForm, tokens: usize) -> Vec<Expert> {
    let mut experts: Vec<Expert> = (0..EXPERTS)
        .map(|_| Expert {
            matrices: [(FF, HIDDEN), (FF, HIDDEN), (HIDDEN, FF)].map(|shape| Matrix::random(rng, form, shape)),
            rows: Vec::new(),
        })
        .collect();
    for token in 0..tokens {
        // ROUTED consecutive experts from a random start: distinct, and unevenly loaded
        let start = rng.next() as usize % EXPERTS;
        for k in 0..ROUTED {
            experts[(start + k) % EXPERTS].rows.push(token as u32);
        }
    }
    experts.retain(|e| !e.rows.is_empty());
    experts
}

/// The CPU products of one expert's rows: (Gate and Up side by side, Down of SwiGLU).
fn reference(expert: &Expert, activations: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let [gate, up, down] = &expert.matrices;
    let (mut gate_up, mut out) = (Vec::new(), Vec::new());
    for &row in &expert.rows {
        let input = &activations[row as usize * HIDDEN..][..HIDDEN];
        let (g, u) = (gate.apply(input), up.apply(input));
        let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        gate_up.extend(g);
        gate_up.extend(u);
        out.extend(down.apply(&h));
    }
    (gate_up, out)
}

/// `||a - b|| / ||b||`.
pub(crate) fn relative_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    let difference = norm(&mut a.iter().zip(b).map(|(x, y)| f64::from(x - y)));
    difference / norm(&mut b.iter().map(|y| f64::from(*y)))
}

/// `floats` F32 values of the bank buffer `index`, from float `start`.
fn read(layer: &OriginalMmqLayer<'_, '_>, index: usize, (start, floats): (usize, usize)) -> Vec<f32> {
    let mut bytes = vec![0u8; floats * 4];
    let bank = layer.bank().expect("bank");
    bank.buffers[index].as_ref().expect("buffer").copy_to_range(start * 4, &mut bytes).expect("read back");
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn upload<'c>(context: &'c Context<'c>, experts: &[Expert]) -> Vec<[DeviceBuffer<'c>; 3]> {
    let matrix = |matrix: &Matrix| {
        let mut buffer = context.allocate(matrix.bytes.len()).expect("weight buffer");
        buffer.copy_from(&matrix.bytes).expect("weight upload");
        buffer
    };
    experts.iter().map(|expert| expert.matrices.each_ref().map(matrix)).collect()
}

/// The relative errors of (Gate and Up, Down) of the group the layer has just run.
fn group_errors(layer: &OriginalMmqLayer<'_, '_>, group: &[Expert], activations: &[f32]) -> (f64, f64) {
    let start = layer.bounds[layer.next] as usize;
    let nr = layer.bounds[layer.next + layer.staged] as usize - start;
    let gate_up = read(layer, GU, (start * 2 * FF, nr * 2 * FF));
    let out = read(layer, D, (0, nr * HIDDEN));
    let (cpu_gate_up, cpu_out): (Vec<_>, Vec<_>) = group.iter().map(|e| reference(e, activations)).unzip();
    (relative_error(&gate_up, &cpu_gate_up.concat()), relative_error(&out, &cpu_out.concat()))
}

fn formats(form: ServedExpertForm) -> [MmqFormat; 3] {
    match form {
        ServedExpertForm::Q8 => [MmqFormat::Q8GateUp, MmqFormat::Q8GateUp, MmqFormat::Q8Down],
        ServedExpertForm::Trellis => [MmqFormat::TrellisGateUp, MmqFormat::TrellisGateUp, MmqFormat::TrellisDown],
    }
}

/// Runs the grouped multiply of `experts` and returns the worst relative error of (Gate and Up, Down) over the groups.
fn worst_errors<'c>(
    context: &'c Context<'c>,
    form: ServedExpertForm,
    experts: &[Expert],
    activations: &[f32],
) -> (f64, f64) {
    let tokens = (activations.len() / HIDDEN) as u32;
    let mut workspace = context.native_integer_iq3_mmq_original_formats_workspace().expect("workspace");
    workspace.serve_weight_file_experts(form);
    workspace.enable_original_expert_groups(1024).expect("group bank");
    let weights = upload(context, experts);
    let counts: Vec<u32> = experts.iter().map(|e| e.rows.len() as u32).collect();
    let rows: Vec<u32> = experts.iter().flat_map(|e| e.rows.iter().copied()).collect();
    let mut layer = workspace.prepare_original_expert_layer(activations, tokens, &counts, &rows).expect("layer");
    let mut worst = (0f64, 0f64);
    for (group, sets) in experts.chunks(16).zip(weights.chunks(16)) {
        for set in sets {
            layer.stage_expert(formats(form), [&set[0], &set[1], &set[2]]).expect("stage");
        }
        drop(layer.run_group().expect("group"));
        let (gate_up, down) = group_errors(&layer, group, activations);
        worst = (worst.0.max(gate_up), worst.1.max(down));
        layer.finish_group().expect("finish group");
    }
    layer.finish().expect("finish");
    drop(weights);
    workspace.close().expect("close");
    worst
}

fn matches_the_cpu_reference(form: ServedExpertForm) {
    crate::arch_ptx::with_thread_kernel_set(&crate::QWEN4_35B, || {
        let driver = Driver::load().expect("driver");
        let device = driver.device(0).expect("device 0");
        let context = device.create_context(8 << 30).expect("context");
        for tokens in TOKEN_COUNTS {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            let experts = experts(&mut rng, form, tokens);
            let activations: Vec<f32> = (0..tokens * HIDDEN).map(|_| rng.unit() * 2.0 - 1.0).collect();
            let (gate_up, down) = worst_errors(&context, form, &experts, &activations);
            eprintln!("{form:?} grouped multiply vs CPU, {tokens} tokens: gate/up {gate_up:e}, down {down:e}");
            assert!(gate_up < 0.02 && down < 0.03, "gate/up {gate_up:e}, down {down:e}");
        }
    });
}

#[test]
#[ignore = "GPU; no model"]
fn q8_grouped_multiply_matches_the_cpu_reference() {
    matches_the_cpu_reference(ServedExpertForm::Q8);
}

#[test]
#[ignore = "GPU; no model"]
fn trellis_grouped_multiply_matches_the_cpu_reference() {
    matches_the_cpu_reference(ServedExpertForm::Trellis);
}
