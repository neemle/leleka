//! The verify window's grouped expert kernels of weight-file experts, Q8_0 and trellis, against a CPU reference
//! (STRA-412): one window group of the Qwen4-35B shape whose routed experts are all resident, run through the probe.
//! The reference multiplies the decoded weights by the unquantized activations.
//!
//! Run: `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored --nocapture window_experts`
use super::*;
use crate::mmq::resident::original_group::weight_file_reference_gpu::{Matrix, Rng, relative_error};
use crate::{Driver, OriginalExpertCache, OriginalVerifyGpuPlan, QWEN4_35B};
use leleka_model_format::qwen4exp::{ServedExpertForm, TRELLIS_EXPERT_KIND};

const LAYER: usize = 5;
const HIDDEN: usize = 2048;
const FF: usize = 512;
const ROUTED: usize = 8;
/// Rows of the group: enough entries of one expert to fill a pass of four activations and leave a rest.
const ROWS: usize = 7;
/// The experts the rows are routed over.
const ROUTED_OVER: usize = 11;

/// Gate, Up and Down of one expert, and its blob as the window reads it.
struct Expert {
    matrices: [Matrix; 3],
}

impl Expert {
    fn random(rng: &mut Rng, form: ServedExpertForm) -> Self {
        let shapes = [(FF, HIDDEN), (FF, HIDDEN), (HIDDEN, FF)];
        Self { matrices: shapes.map(|shape| Matrix::random(rng, form, shape)) }
    }

    fn blob(&self) -> Vec<u8> {
        self.matrices.iter().flat_map(|matrix| matrix.bytes.iter().copied()).collect()
    }

    fn apply(&self, input: &[f32]) -> Vec<f32> {
        let [gate, up, down] = &self.matrices;
        let (g, u) = (gate.apply(input), up.apply(input));
        let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        down.apply(&h)
    }
}

/// `ROUTED` distinct experts per row, consecutive from a start that walks over the experts.
fn routes() -> Vec<i32> {
    (0..ROWS).flat_map(|row| (0..ROUTED).map(move |k| ((3 * row + k) % ROUTED_OVER) as i32)).collect()
}

fn kind(form: ServedExpertForm) -> u32 {
    match form {
        ServedExpertForm::Q8 => 8,
        ServedExpertForm::Trellis => TRELLIS_EXPERT_KIND,
    }
}

fn resident<'c>(context: &'c Context<'c>, experts: &[Expert], blob: usize) -> OriginalExpertCache<'c> {
    let mut cache = context.original_expert_cache_uniform(experts.len(), 40, 256, blob).expect("cache");
    for (expert, weights) in experts.iter().enumerate() {
        let slot = cache.admit(LAYER, expert).expect("admit");
        assert!(slot >= 0);
        cache.probe_fill_slot(slot as usize, &weights.blob()).expect("fill");
    }
    cache
}

/// The GPU plan of a group whose entries are all resident: one group per expert, its entries in routing order.
fn plan_of(ids: &[i32], cache: &OriginalExpertCache<'_>) -> OriginalVerifyGpuPlan {
    let mut plan = OriginalVerifyGpuPlan::new();
    for expert in 0..ROUTED_OVER as i32 {
        let entries: Vec<_> = (0..ids.len()).filter(|&i| ids[i] == expert).map(|i| i as _).collect();
        if !entries.is_empty() {
            plan.push_vram(cache.resident_slot(LAYER, expert as usize).expect("resident") as _, entries);
        }
    }
    plan
}

fn window_outputs<'c>(
    context: &'c Context<'c>,
    form: ServedExpertForm,
    experts: &[Expert],
    (activation, ids): (&[f32], &[i32]),
) -> Vec<f32> {
    let formats = OriginalVerifyExpertFormats::new([(kind(form), kind(form)); 40], HIDDEN, FF).expect("formats");
    let blob = formats.blob_bytes(LAYER).expect("blob bytes");
    assert_eq!(blob, experts[0].blob().len(), "the served layout of an expert");
    let geometry = probe_geometry::expert_probe_geometry_of(&QWEN4_35B, 8, blob);
    let mut probe = context.expert_tier_probe_over(geometry, formats).expect("probe");
    let cache = resident(context, experts, blob);
    let parts = probe
        .run_group(LAYER, activation, ids, |rows, sink, copy| {
            sink.publish_gpu_plan(&plan_of(rows.ids, &cache), &cache, None, copy)?;
            sink.with_output(|out| {
                out.fill(0.0);
                Ok(())
            })
        })
        .expect("group");
    probe.close().expect("probe close");
    cache.close().expect("cache close");
    parts
}

fn matches_the_cpu_reference(form: ServedExpertForm) {
    crate::arch_ptx::with_thread_kernel_set(&QWEN4_35B, || {
        let driver = Driver::load().expect("driver");
        let device = driver.device(0).expect("device 0");
        let context = device.create_context(8 << 30).expect("context");
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let experts: Vec<Expert> = (0..ROUTED_OVER).map(|_| Expert::random(&mut rng, form)).collect();
        let activation: Vec<f32> = (0..ROWS * HIDDEN).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let ids = routes();
        let parts = window_outputs(&context, form, &experts, (&activation, &ids));
        let mut worst = 0f64;
        for (entry, &expert) in ids.iter().enumerate() {
            let input = &activation[entry / ROUTED * HIDDEN..][..HIDDEN];
            let reference = experts[expert as usize].apply(input);
            worst = worst.max(relative_error(&parts[entry * HIDDEN..][..HIDDEN], &reference));
        }
        eprintln!("{form:?} window experts vs CPU: worst relative error of {} entries {worst:e}", ids.len());
        assert!(worst < 0.03, "{worst:e}");
    });
}

#[test]
#[ignore = "GPU; no model"]
fn q8_window_experts_match_the_cpu_reference() {
    matches_the_cpu_reference(ServedExpertForm::Q8);
}

#[test]
#[ignore = "GPU; no model"]
fn trellis_window_experts_match_the_cpu_reference() {
    matches_the_cpu_reference(ServedExpertForm::Trellis);
}
