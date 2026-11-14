//! Tests of prefill_stage_gdn_gpu by topic (moved out of the test file by STRA-338):
//! gdn_recurrence_equals_the_original_bit_for_bit, gdn_recurrence_kh_equals_the_original_bit_for_bit.

use super::{
    A, Context, DeviceBuffer, ENABLE, Kernel, KernelArguments, KernelModule, Old, Rng, download, f32_bytes, ffi, hd,
    upload, words,
};
use crate::ple_batch_ffi::LinearLaunch;

/// The device, the original kernels' launcher and the staged-kernel module shared by the GDN proofs.
pub(super) struct Rig<'a> {
    pub(super) context: &'a Context<'a>,
    pub(super) stream: usize,
    pub(super) old: Old<'a>,
    pub(super) stage: KernelModule,
}

/// Opens the device with a `context_bytes` budget and a GDN batch for `prompt` rows and runs `body` on the rig.
pub(super) fn with_rig(context_bytes: usize, prompt: usize, body: impl FnOnce(&Rig<'_>)) {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(context_bytes).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let batch = context.gdn_prefill_batch_for_prompt(prompt).expect("gdn batch");
    let funcs = batch.functions.as_ref().expect("functions");
    let old = Old { context: &context, stream, funcs };
    let guard = context.enter().expect("enter");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    body(&Rig { context: &context, stream, old, stage });
}

const STATE_LEN: usize = 128 * 48 * 128;

/// The inputs and the paired outputs of one recurrence: `_o` the Original's, `_n` the new kernel's.
struct RecBuffers<'c> {
    sin: DeviceBuffer<'c>,
    h_d: DeviceBuffer<'c>,
    gate_d: DeviceBuffer<'c>,
    beta_d: DeviceBuffer<'c>,
    sout_o: DeviceBuffer<'c>,
    sout_n: DeviceBuffer<'c>,
    oc_o: DeviceBuffer<'c>,
    oc_n: DeviceBuffer<'c>,
    wo: DeviceBuffer<'c>,
    wn: DeviceBuffer<'c>,
}

impl<'c> RecBuffers<'c> {
    /// `variant`: 0 clean, 1 an infinite state value, 2 a NaN in the input, 3 products that overflow. The q/k rows are
    /// L2-normalised in the real chain; they are kept O(1/sqrt(S)) here so the state stays bounded over the chunk.
    fn new(context: &'c Context<'c>, rng: &mut Rng, t: usize, variant: u8) -> Self {
        let mut state: Vec<f32> = (0..STATE_LEN).map(|_| rng.f(0.05)).collect();
        let mut h: Vec<f32> = (0..t * 10240).map(|_| rng.f(0.2)).collect();
        let gate: Vec<f32> = (0..t * 48).map(|_| -rng.f(0.6).abs()).collect();
        let beta: Vec<f32> = (0..t * 48).map(|_| (rng.f(0.5) + 0.5).abs()).collect();
        match variant {
            1 => state[1234] = f32::INFINITY,
            // a state that overflows: both kernels must raise the witness
            3 => {
                state[1234] = 3.0e38;
                h[5 * 10240 + 4096 + 300] = 3.0e38;
            }
            2 => h[100 * 10240 + 2 * 2048 + 777] = f32::NAN,
            _ => {}
        }
        let zero = |bytes: usize| upload(context, &vec![0u8; bytes]);
        Self {
            sin: upload(context, &f32_bytes(&state)),
            h_d: upload(context, &f32_bytes(&h)),
            gate_d: upload(context, &f32_bytes(&gate)),
            beta_d: upload(context, &f32_bytes(&beta)),
            sout_o: zero(STATE_LEN * 4),
            sout_n: zero(STATE_LEN * 4),
            oc_o: zero(t * 6144 * 4),
            oc_n: zero(t * 6144 * 4),
            wo: upload(context, &[0u8; 16]),
            wn: upload(context, &[0u8; 16]),
        }
    }

    /// The Original's `gdn_rec_cols_pipe` launch writing `sout`, `oc` and the witness `w`.
    fn old_launch(
        &self,
        t: usize,
        (sout, oc, w): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    ) -> (Kernel, [u32; 3], [u32; 3], Vec<ffi::KernelArg>) {
        let args = vec![
            ffi::KernelArg::Pointer(hd(&self.sin)),
            ffi::KernelArg::Pointer(hd(sout)),
            ffi::KernelArg::Pointer(hd(&self.h_d)),
            ffi::KernelArg::Pointer(hd(&self.gate_d)),
            ffi::KernelArg::Pointer(hd(&self.beta_d)),
            ffi::KernelArg::Pointer(hd(oc)),
            ffi::KernelArg::I64(t as i64),
            ffi::KernelArg::Pointer(hd(w)),
        ];
        (Kernel::RecColsPipe, [192, 1, 1], [32, 4, 1], args)
    }

    /// The arguments of the new recurrence kernels writing `sout`, `oc` and the witness `w`.
    fn new_args(
        &self,
        t: usize,
        (sout, oc, w): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    ) -> KernelArguments {
        KernelArguments::new(vec![
            A::Address(hd(&self.sin)),
            A::Address(hd(sout)),
            A::Address(hd(&self.h_d)),
            A::Address(hd(&self.gate_d)),
            A::Address(hd(&self.beta_d)),
            A::Address(hd(oc)),
            A::I64(t as i64),
            A::Address(hd(w)),
        ])
    }

    /// Readout and next state equal word for word (a NaN payload is a value too) and the witnesses agree.
    fn assert_equal(&self, label: &str, case: usize, t: usize) {
        assert_eq!(download(&self.oc_o, t * 6144 * 4), download(&self.oc_n, t * 6144 * 4), "{label}: readout");
        assert_eq!(download(&self.sout_o, STATE_LEN * 4), download(&self.sout_n, STATE_LEN * 4), "{label}: next state");
        assert_eq!(words(&self.wo, 1), words(&self.wn, 1), "case {case}: state witness");
    }
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_recurrence_equals_the_original_bit_for_bit() {
    with_rig(6usize << 30, 2048, |rig| {
        let mut rng = Rng(0xfeedfacecafebeef);
        for (case, t) in [(0, 1usize), (1, 7), (2, 200), (3, 1500), (4, 200)] {
            rec_case(rig, &mut rng, (case, t));
        }
    });
}

/// One token count: the Original, then the new kernel, bit-identical outputs, then the timing of both.
fn rec_case(rig: &Rig<'_>, rng: &mut Rng, (case, t): (usize, usize)) {
    let (context, stream) = (rig.context, rig.stream);
    let b = RecBuffers::new(context, rng, t, if case == 4 { 3 } else { 0 });
    let outs = (&b.sout_o, &b.oc_o, &b.wo);
    rig.old.run(vec![b.old_launch(t, outs)]);
    let guard = context.enter().expect("enter");
    let mut args = b.new_args(t, (&b.sout_n, &b.oc_n, &b.wn));
    let started = std::time::Instant::now();
    rig.stage.launch(crate::prefill_stage::GDN_REC, LinearLaunch::new(192, 128, stream), &mut args).expect("launch");
    context.driver.api.synchronize().expect("sync");
    let new_ms = started.elapsed().as_secs_f64() * 1e3;
    guard.finish().expect("finish");
    b.assert_equal(&format!("case {case} (t={t})"), case, t);
    // timing of both, drained
    let started = std::time::Instant::now();
    rig.old.run(vec![b.old_launch(t, outs)]);
    let old_ms = started.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "PREFILL-GDN rec case {case} t={t}: equal (state {} floats, witness {:?}); \
         original {old_ms:.3} ms, new {new_ms:.3} ms",
        STATE_LEN,
        words(&b.wn, 1)
    );
}

/// Row 2.4 (upstream 4e69f974): the recurrence with one thread for the three value heads of a key head
/// (`leleka_prefill_gdn_rec_kh`, grid 64 x 128) equals the Original's `gdn_rec_cols_pipe` (state out, readout,
/// witness) bit for bit, for token counts around the staging block (8) and the real chunk sizes, with a state that
/// overflows; and the timing of the three
/// recurrences on warm data (`PREFILL-GDN rec-kh timing`).
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_recurrence_kh_equals_the_original_bit_for_bit() {
    with_rig(10usize << 30, 2048, |rig| {
        let mut rng = Rng(0x0badc0ffee0ddf00);
        // (token count, variant): 0 clean, 1 an infinite state value, 2 a NaN in the input, 3 products that overflow
        let cases = [(1usize, 0u8), (2, 0), (7, 0), (8, 0), (9, 0), (200, 0), (200, 1), (201, 2), (200, 3)];
        let cases = cases.into_iter().chain([(1500, 0), (2048, 0), (8192, 0)]);
        for (case, (t, variant)) in cases.enumerate() {
            kh_case(rig, &mut rng, case, (t, variant));
        }
    });
}

/// One token count of the key-head recurrence: bit-identical to the Original, the witness raised exactly for a
/// non-finite state or input, and (for long clean chunks) the timing of the three recurrences.
fn kh_case(rig: &Rig<'_>, rng: &mut Rng, case: usize, (t, variant): (usize, u8)) {
    let (context, stream) = (rig.context, rig.stream);
    let b = RecBuffers::new(context, rng, t, variant);
    rig.old.run(vec![b.old_launch(t, (&b.sout_o, &b.oc_o, &b.wo))]);
    let guard = context.enter().expect("enter");
    let mut args = b.new_args(t, (&b.sout_n, &b.oc_n, &b.wn));
    rig.stage
        .launch(crate::prefill_stage::GDN_REC_KH, LinearLaunch::new(64, 128, stream), &mut args)
        .expect("launch kh");
    context.driver.api.synchronize().expect("sync");
    guard.finish().expect("finish");
    // compare the bytes as words: a NaN payload is a value too
    b.assert_equal(&format!("case {case} (t={t}, variant {variant})"), case, t);
    let w = words(&b.wn, 1)[0];
    if variant == 1 || variant == 2 {
        assert_ne!(w, 0, "case {case}: the witness must be raised for a non-finite state / input");
    } else if variant == 0 {
        assert_eq!(w, 0, "case {case}: a clean chunk must not raise the witness");
    }
    if t >= 1500 && variant == 0 {
        kh_timing(rig, &b, t);
    }
    eprintln!(
        "PREFILL-GDN rec-kh case {case} t={t} variant {variant}: readout, state and witness ({w}) equal the \
         original"
    );
}

/// Timing on warm data: 20 launches of each recurrence, drained once.
fn kh_timing(rig: &Rig<'_>, b: &RecBuffers<'_>, t: usize) {
    let reps = 20;
    let (kh, rec) = (LinearLaunch::new(64, 128, rig.stream), LinearLaunch::new(192, 128, rig.stream));
    let t0 = std::time::Instant::now();
    rig.old.run((0..reps).map(|_| b.old_launch(t, (&b.sout_o, &b.oc_o, &b.wo))).collect());
    let old_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let guard = rig.context.enter().expect("enter");
    let mut keep = Vec::new();
    let t1b = std::time::Instant::now();
    for _ in 0..reps {
        let mut a = b.new_args(t, (&b.sout_n, &b.oc_n, &b.wn));
        rig.stage.launch(crate::prefill_stage::GDN_REC_KH, kh, &mut a).expect("launch kh");
        keep.push(a);
    }
    rig.context.driver.api.synchronize().expect("sync");
    let kh_ms = t1b.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let t2 = std::time::Instant::now();
    for _ in 0..reps {
        let mut a = b.new_args(t, (&b.sout_n, &b.oc_n, &b.wn));
        rig.stage.launch(crate::prefill_stage::GDN_REC, rec, &mut a).expect("launch rec");
        keep.push(a);
    }
    rig.context.driver.api.synchronize().expect("sync");
    let rec_ms = t2.elapsed().as_secs_f64() * 1e3 / reps as f64;
    guard.finish().expect("finish");
    eprintln!(
        "PREFILL-GDN rec-kh timing t={t}: original gdn_rec_cols_pipe {old_ms:.3} ms, \
         leleka_prefill_gdn_rec {rec_ms:.3} ms, kh {kh_ms:.3} ms per launch (mean of {reps}, warm)"
    );
}
