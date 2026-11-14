//! GPU parity of the EXPERIMENTAL tensor-core scan of the prompt GDN recurrence (`gdn_prefill_tc.cu`, ledger row U1)
//! against the sequential `leleka_prefill_gdn_rec` kernel (bit-identical to the Original's recurrence). The scan is
//! LOSSY by design: this test is the upstream harness's gate (1e-4 absolute / relative, `gdn_rec_parity`), not an
//! identity probe, and the quality gate of docs/quality-gate.md decides whether it may ever be used. Needs a CUDA
//! device with compute capability 12 and no model:
//!   LELEKA_PREFILL_STAGE_GPU=yes cargo test -p leleka-cuda-driver --features cuda-driver --release --lib \
//!     gdn_tensor_core_scan -- --ignored --nocapture
//! Every case is run and printed before the verdict, so one run shows all failures (`PREFILL-GDN-TC` lines).

use super::gdn_recurrence_equals_the_original::{Rig, with_rig};
use super::{A, Context, DeviceBuffer, KernelArguments, KernelModule, Rng, download, f32_bytes, hd, upload, words};
use crate::gdn_prefill_tc as tc;
use crate::ple_batch_ffi::LinearLaunch;

const STATE_LEN: usize = 128 * 48 * 128;
/// The prompt device's dequantization scratch the scan runs in.
const SCRATCH: usize = 52_428_800;
/// Upstream's gate: |scan - sequential| <= 1e-4 max(1, |sequential|), element by element.
const TOLERANCE: f32 = 1e-4;
/// Ill-conditioned inputs (identical keys, no decay): T = (I + A)^-1 grows; reported, with a looser bound.
const STRESS_TOLERANCE: f32 = 1e-3;

/// What a case feeds the recurrence.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Inputs {
    /// Unit q/k, decay exp(-0.02..-0.7), beta 0.05..1, v and state O(1): the shape of a real prompt.
    Typical,
    /// Almost no decay and beta near 1: the state keeps everything it was given.
    NoDecay,
    /// v 8x and the state 4x larger than typical (the per-chunk power-of-two scales move).
    Large,
    /// Every token of a key head has (almost) the same k, beta 1, no decay: T = (I + A)^-1 spans 2^30.
    CollinearKeys,
    /// One infinite value in the prior state: both kernels must raise the witness.
    InfiniteState,
}

impl Inputs {
    fn stress(self) -> bool {
        matches!(self, Self::CollinearKeys | Self::NoDecay)
    }
}

/// A unit vector of `n` values from the generator (the L2 norm of the real chain).
fn unit(rng: &mut Rng, out: &mut [f32]) {
    out.iter_mut().for_each(|x| *x = rng.f(1.0));
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    out.iter_mut().for_each(|x| *x /= norm);
}

/// One run's inputs on the host: state [128][48][128], h [t][10240] (q | k | v), gate and beta [t][48].
struct Host {
    state: Vec<f32>,
    h: Vec<f32>,
    gate: Vec<f32>,
    beta: Vec<f32>,
}

fn generate(rng: &mut Rng, t: usize, kind: Inputs) -> Host {
    let (state_scale, v_scale) = if kind == Inputs::Large { (4.0, 8.0) } else { (0.5, 1.0) };
    let mut state: Vec<f32> = (0..STATE_LEN).map(|_| rng.f(state_scale)).collect();
    if kind == Inputs::InfiniteState {
        state[1234] = f32::INFINITY;
    }
    let mut h = vec![0.0f32; t * 10240];
    let first_k: Vec<f32> = (0..16 * 128).map(|_| rng.f(1.0)).collect();
    for row in h.chunks_mut(10240) {
        for head in 0..16 {
            unit(rng, &mut row[head * 128..(head + 1) * 128]);
            let k = &mut row[2048 + head * 128..2048 + (head + 1) * 128];
            unit(rng, k);
            if kind == Inputs::CollinearKeys {
                k.iter_mut().zip(&first_k[head * 128..]).for_each(|(x, f)| *x = f + 1e-3 * *x);
                let norm = k.iter().map(|x| x * x).sum::<f32>().sqrt();
                k.iter_mut().for_each(|x| *x /= norm);
            }
        }
        row[4096..].iter_mut().for_each(|x| *x = rng.f(v_scale));
    }
    let (gate, beta) = match kind {
        Inputs::NoDecay | Inputs::CollinearKeys => (vec![-1e-3; t * 48], vec![0.95; t * 48]),
        _ => (
            (0..t * 48).map(|_| -0.02 - rng.f(0.34).abs() * 2.0).collect(),
            (0..t * 48).map(|_| 0.05 + (rng.f(0.5) + 0.5).abs() * 0.95).collect(),
        ),
    };
    Host { state, h, gate, beta }
}

/// The device side of one case; `_s` the sequential kernel's outputs, `_t` the scan's.
struct Device<'c> {
    sin: DeviceBuffer<'c>,
    h: DeviceBuffer<'c>,
    gate: DeviceBuffer<'c>,
    beta: DeviceBuffer<'c>,
    sout_s: DeviceBuffer<'c>,
    sout_t: DeviceBuffer<'c>,
    y_s: DeviceBuffer<'c>,
    y_t: DeviceBuffer<'c>,
    w_s: DeviceBuffer<'c>,
    w_t: DeviceBuffer<'c>,
    scratch: DeviceBuffer<'c>,
}

impl<'c> Device<'c> {
    fn new(context: &'c Context<'c>, host: &Host, t: usize) -> Self {
        let zero = |bytes: usize| upload(context, &vec![0u8; bytes]);
        Self {
            sin: upload(context, &f32_bytes(&host.state)),
            h: upload(context, &f32_bytes(&host.h)),
            gate: upload(context, &f32_bytes(&host.gate)),
            beta: upload(context, &f32_bytes(&host.beta)),
            sout_s: zero(STATE_LEN * 4),
            sout_t: zero(STATE_LEN * 4),
            y_s: zero(t * 6144 * 4),
            y_t: zero(t * 6144 * 4),
            w_s: zero(16),
            w_t: zero(16),
            scratch: context.allocate(SCRATCH).expect("scratch"),
        }
    }
    fn io(&self) -> tc::RecurrenceIo {
        tc::RecurrenceIo {
            state_in: hd(&self.sin),
            state_out: hd(&self.sout_t),
            h: hd(&self.h),
            gate: hd(&self.gate),
            beta: hd(&self.beta),
            y: hd(&self.y_t),
            witness: hd(&self.w_t),
            scratch: hd(&self.scratch),
        }
    }
    /// A sequential kernel (`entry` of the stage module, `grid` blocks of 128 threads) into the `_s` buffers.
    fn run_sequential(&self, rig: &Rig<'_>, t: usize, (entry, grid): (usize, u32)) {
        let mut args = KernelArguments::new(vec![
            A::Address(hd(&self.sin)),
            A::Address(hd(&self.sout_s)),
            A::Address(hd(&self.h)),
            A::Address(hd(&self.gate)),
            A::Address(hd(&self.beta)),
            A::Address(hd(&self.y_s)),
            A::I64(t as i64),
            A::Address(hd(&self.w_s)),
        ]);
        let guard = rig.context.enter().expect("enter");
        let launch = LinearLaunch::new(grid, 128, rig.stream);
        rig.stage.launch(entry, launch, &mut args).expect("launch sequential");
        rig.context.driver.api.synchronize().expect("sync");
        guard.finish().expect("finish");
    }
    /// The prep and scan launches of the plan into the `_t` buffers, `reps` times (the state is re-read from `sin`).
    fn run_scan(&self, (rig, module): (&Rig<'_>, &KernelModule), plan: &tc::ScanPlan, (t, reps): (usize, usize)) {
        let guard = rig.context.enter().expect("enter");
        let mut keep = Vec::new();
        for _ in 0..reps {
            for l in tc::launches(plan, &self.io(), (SCRATCH, t)).expect("launches") {
                let mut args = KernelArguments::new(l.args);
                let launch = LinearLaunch::new(l.grid, l.block, rig.stream);
                module.launch_dynamic(l.entry, launch, l.smem, &mut args).expect("launch scan");
                keep.push(args);
            }
        }
        rig.context.driver.api.synchronize().expect("sync");
        guard.finish().expect("finish");
    }
}

/// Worst element of one tensor against the gate `|a - b| <= tolerance max(1, |b|)`.
#[derive(Default, Clone, Copy)]
struct Worst {
    /// the largest |a - b| / max(1, |b|)
    scaled: f32,
    /// the largest |b|
    reference: f32,
    non_finite: usize,
}

fn compare(scan: &[u8], reference: &[u8]) -> Worst {
    let to_f32 = |b: &[u8]| -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let (a, b) = (to_f32(scan), to_f32(reference));
    let mut worst = Worst::default();
    for (x, y) in a.iter().zip(&b) {
        if !x.is_finite() || !y.is_finite() {
            worst.non_finite += usize::from(x.is_finite() != y.is_finite());
            continue;
        }
        worst.scaled = worst.scaled.max((x - y).abs() / y.abs().max(1.0));
        worst.reference = worst.reference.max(y.abs());
    }
    worst
}

/// One row of the table.
struct Row {
    label: String,
    readout: Worst,
    state: Worst,
    witness: (u32, u32),
    tolerance: f32,
}

impl Row {
    fn failure(&self, kind: Inputs) -> Option<String> {
        let (w_scan, w_ref) = self.witness;
        let expect_bad = kind == Inputs::InfiniteState;
        if (w_ref != 0) != expect_bad || (w_scan != 0) != expect_bad {
            return Some(format!("witness scan {w_scan} sequential {w_ref} (expected {})", u32::from(expect_bad)));
        }
        if expect_bad {
            return None;
        }
        let bad = |w: &Worst| w.scaled > self.tolerance || w.non_finite > 0;
        (bad(&self.readout) || bad(&self.state)).then(|| "beyond the gate".to_string())
    }
}

/// One token count, one input kind, one plan: the sequential kernel, then the scan, then the comparison.
fn case(rig: &Rig<'_>, module: &KernelModule, host_of: (&Host, Inputs), (t, plan): (usize, &tc::ScanPlan)) -> Row {
    let (host, kind) = host_of;
    let device = Device::new(rig.context, host, t);
    device.run_sequential(rig, t, (crate::prefill_stage::GDN_REC, 192));
    device.run_scan((rig, module), plan, (t, 1));
    let readout = compare(&download(&device.y_t, t * 6144 * 4), &download(&device.y_s, t * 6144 * 4));
    let state = compare(&download(&device.sout_t, STATE_LEN * 4), &download(&device.sout_s, STATE_LEN * 4));
    Row {
        label: format!("t={t} {kind:?} tiles={} chunks/block={}", plan.tiles(), plan.chunks()),
        readout,
        state,
        witness: (words(&device.w_t, 1)[0], words(&device.w_s, 1)[0]),
        tolerance: if kind.stress() { STRESS_TOLERANCE } else { TOLERANCE },
    }
}

fn print(row: &Row) {
    let w = |w: &Worst| format!("{:.2e} (max|ref| {:.3}, {} non-finite)", w.scaled, w.reference, w.non_finite);
    eprintln!(
        "PREFILL-GDN-TC {}: readout {} state {} witness scan {} seq {} gate {:.0e}",
        row.label,
        w(&row.readout),
        w(&row.state),
        row.witness.0,
        row.witness.1,
        row.tolerance
    );
}

/// The device's plan, or None (with the reason printed) when this card cannot run the asset.
fn device_plan(module: &KernelModule, rig: &Rig<'_>) -> Option<tc::ScanPlan> {
    let guard = rig.context.enter().expect("enter");
    let geometry = module.device_geometry().expect("device geometry");
    guard.finish().expect("finish");
    match tc::plan(true, geometry, SCRATCH) {
        Ok(plan) => Some(plan),
        Err(refusal) => {
            eprintln!("PREFILL-GDN-TC skipped: {refusal} ({geometry:?})");
            None
        }
    }
}

fn load_module(rig: &Rig<'_>) -> KernelModule {
    tc::admit().expect("gdn_prefill_tc.ptx must match its pin");
    let guard = rig.context.enter().expect("enter");
    let module = KernelModule::load(tc::PTX, tc::ENTRIES).expect("tensor-core scan module");
    guard.finish().expect("finish");
    module
}

/// Token counts of the gate: every chunk edge near 32, 128 (the dispatch minimum), the super-block edge of the
/// scratch (1,760) and of upstream's 2,048, the harness's 4,099 and a full 8,192-token prompt chunk, then eight
/// pseudo-random lengths up to 4,099.
fn token_counts(rng: &mut Rng) -> Vec<usize> {
    let mut counts = vec![
        1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 255, 256, 257, 1000, 1759, 1760, 1761, 2047, 2048, 2049,
        3520, 3521, 4096, 4097, 4099, 8192,
    ];
    counts.extend((0..8).map(|_| 1 + (rng.next() % 4099) as usize));
    counts
}

/// The cases run so far, and what they run on.
struct Gate<'a> {
    rig: &'a Rig<'a>,
    module: KernelModule,
    rng: Rng,
    table: Vec<(Row, Inputs)>,
}

impl Gate<'_> {
    fn run(&mut self, t: usize, kind: Inputs, plan: &tc::ScanPlan) {
        let host = generate(&mut self.rng, t, kind);
        let row = case(self.rig, &self.module, (&host, kind), (t, plan));
        print(&row);
        self.table.push((row, kind));
    }
    /// Typical inputs, every length, both value-tile plans of the 99-KB card.
    fn typical_lengths(&mut self, plan: &tc::ScanPlan) {
        for t in token_counts(&mut self.rng) {
            for tiles in [1, 2] {
                self.run(t, Inputs::Typical, &plan.with_tiles(tiles));
            }
        }
        // small super-blocks chain the state through many launches (in place, as the product does)
        for t in [200, 1000, 4099] {
            self.run(t, Inputs::Typical, &plan.with_chunks(3));
        }
    }
    fn stress(&mut self, plan: &tc::ScanPlan) {
        for kind in [Inputs::NoDecay, Inputs::Large, Inputs::CollinearKeys, Inputs::InfiniteState] {
            for t in [128, 129, 1000, 2049, 8192] {
                self.run(t, kind, plan);
            }
        }
    }
    fn verdict(&self) {
        let fails = |(r, k): &(Row, Inputs)| r.failure(*k).map(|why| format!("{}: {why}", r.label));
        let failures: Vec<String> = self.table.iter().filter_map(fails).collect();
        let (n, list) = (self.table.len(), failures.join("\n"));
        assert!(failures.is_empty(), "{} of {n} cases fail:\n{list}", failures.len());
    }
}

#[test]
#[ignore = "Root-only: needs a CUDA device with compute capability 12"]
fn gdn_tensor_core_scan_stays_within_the_gate_of_the_sequential_recurrence() {
    with_rig(6usize << 30, 2048, |rig| {
        let module = load_module(rig);
        let Some(plan) = device_plan(&module, rig) else { return };
        let mut gate = Gate { rig, module, rng: Rng(0x7e57_0c0d_e5ca_17ed), table: Vec::new() };
        gate.typical_lengths(&plan);
        gate.stress(&plan);
        gate.verdict();
    });
}

/// Timing on warm data, a SYNTHETIC kernel number (not an end-to-end prefill gain): 20 runs of the scan's prep + scan
/// against 20 of the kh recurrence (64 blocks, the product's sequential kernel), for the lengths of a prompt chunk.
/// The span to compare in a real run is the `gdn` stage of the prefill profile.
#[test]
#[ignore = "Root-only: needs a CUDA device with compute capability 12"]
fn gdn_tensor_core_scan_timing_against_the_kh_recurrence() {
    with_rig(6usize << 30, 2048, |rig| {
        let module = load_module(rig);
        let Some(plan) = device_plan(&module, rig) else { return };
        let mut rng = Rng(0x71_3e_71_3e_71_3e);
        for t in [512usize, 2048, 8192] {
            let device = Device::new(rig.context, &generate(&mut rng, t, Inputs::Typical), t);
            let reps = 20;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                device.run_sequential(rig, t, (crate::prefill_stage::GDN_REC_KH, 64));
            }
            let sequential = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let started = std::time::Instant::now();
            device.run_scan((rig, &module), &plan, (t, reps));
            let scan = started.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!(
                "PREFILL-GDN-TC timing t={t} tiles={}: kh recurrence {sequential:.3} ms (one sync each), \
                 tensor-core prep+scan {scan:.3} ms (mean of {reps}, warm; synthetic)",
                plan.tiles()
            );
        }
    });
}
