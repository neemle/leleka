//! Tests of prefill_stage_gr_gpu by topic (moved out of the test file by STRA-338):
//! gr_fused_guards_equal_the_separate_guard_kernels_bit_for_bit.

use super::{
    A, Context, DeviceBuffer, ENABLE, GR_ENTRIES, GR_PTX, KernelModule, Launch, NativeBatchWorkspace, Rng, download,
    f32_bytes, h, run_all, upload,
};

/// Token rows of every case.
const T: usize = 77;
const EPS: f32 = 1e-6;
/// Bytes of the per-row flag words.
const FLAGS_LEN: usize = T * 8 * 4;

/// The device, the workspace stream and the original (`gr`) and staged (`stage`) kernel modules.
struct GrRig<'a> {
    context: &'a Context<'a>,
    workspace: &'a NativeBatchWorkspace<'a>,
    gr: KernelModule,
    stage: KernelModule,
}

impl GrRig<'_> {
    fn run(&self, launches: Vec<Launch<'_>>) {
        run_all(self.context, self.workspace, launches);
    }
}

/// A device address argument.
fn a(b: &DeviceBuffer<'_>) -> A {
    A::Address(h(b))
}

fn zeros<'c>(context: &'c Context<'c>, n: usize) -> DeviceBuffer<'c> {
    upload(context, &vec![0u8; n])
}

/// The first `len` bytes of the Original's and the staged kernel's buffers are equal.
fn assert_same(case: usize, what: &str, (old, new): (&DeviceBuffer<'_>, &DeviceBuffer<'_>), len: usize) {
    assert_eq!(download(old)[..len], download(new)[..len], "case {case}: {what}");
}

fn rnd(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
}

/// The host bytes of one case: R, gamma, g, bo and the injection.
struct Host {
    rb: Vec<u8>,
    wb: Vec<u8>,
    gb: Vec<u8>,
    bob: Vec<u8>,
    injb: Vec<u8>,
}

/// Cases: clean, a non-finite R word, a non-finite gate word, an overflowing product.
fn host_inputs(rng: &mut Rng, case: usize) -> Host {
    let t = T;
    let mut r = rnd(rng, t * 10240, 3.0);
    let gamma = rnd(rng, 10240, 2.0);
    let mut g = rnd(rng, t * 10240, 4.0);
    let bo = rnd(rng, t * 2560, 1.0);
    let inj = rnd(rng, t * 4, 2.0);
    match case {
        1 => r[5 * 10240 + 777] = f32::INFINITY,
        2 => g[9 * 10240 + 3000] = f32::NAN,
        3 => r[11 * 10240 + 100] = 3.0e38,
        _ => {}
    }
    Host { rb: f32_bytes(&r), wb: f32_bytes(&gamma), gb: f32_bytes(&g), bob: f32_bytes(&bo), injb: f32_bytes(&inj) }
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gr_fused_guards_equal_the_separate_guard_kernels_bit_for_bit() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(4usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let guard = context.enter().expect("enter");
    let gr = KernelModule::load(GR_PTX, GR_ENTRIES).expect("gr module");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    let rig = GrRig { context: &context, workspace: &workspace, gr, stage };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    for case in 0..4 {
        guard_case(&rig, &mut rng, case);
    }
}

/// One case through the four phases (norm, mix, fused write + next norm, plain write); every phase's outputs and
/// flag words equal the Original's kernels followed by the separate guard kernels.
fn guard_case(rig: &GrRig<'_>, rng: &mut Rng, case: usize) {
    let host = host_inputs(rng, case);
    let norm = norm_phase(rig, &host, case);
    let fl2 = mix_phase(rig, &host, &norm, case);
    let (fl3, bo_d, inj_d) = write_phase(rig, &host, &norm.w, case);
    let fl4 = plain_write_phase(rig, &host, (&bo_d, &inj_d), case);
    let raised = [&norm.fl_n, &fl2, &fl3, &fl4].iter().any(|f| download(f).iter().any(|b| *b != 0));
    eprintln!("PREFILL-GR case {case}: outputs and flags equal (flags raised: {raised})");
    if case == 0 {
        assert!(!raised, "the clean case must raise nothing");
    } else if case < 3 {
        assert!(raised, "case {case} must raise a flag in both arms");
    }
}

/// What the later phases reuse from the norm phase: both R copies, gamma, both row scales and the staged flags.
struct NormOut<'c> {
    r_old: DeviceBuffer<'c>,
    r_new: DeviceBuffer<'c>,
    w: DeviceBuffer<'c>,
    rs_o: DeviceBuffer<'c>,
    rs_n: DeviceBuffer<'c>,
    fl_n: DeviceBuffer<'c>,
}

fn norm_phase<'c>(rig: &GrRig<'c>, host: &Host, case: usize) -> NormOut<'c> {
    let (c, t, gr, stage) = (rig.context, T, &rig.gr, &rig.stage);
    let (r_old, r_new) = (upload(c, &host.rb), upload(c, &host.rb));
    let w = upload(c, &host.wb);
    let (rs_o, rs_n, xn_o, xn_n) = (zeros(c, t * 16), zeros(c, t * 16), zeros(c, t * 20480), zeros(c, t * 20480));
    let (fl_o, fl_n) = (zeros(c, FLAGS_LEN), zeros(c, FLAGS_LEN));
    rig.run(vec![
        (gr, 0, t * 4, 256, vec![a(&r_old), a(&w), A::F32(EPS), a(&rs_o), a(&xn_o), A::NullAddress]),
        (gr, 5, (t * 10240).div_ceil(256), 256, vec![a(&r_old), a(&rs_o), a(&w), a(&fl_o), A::I64(t as i64)]),
        (stage, 3, t * 4, 256, vec![a(&r_new), a(&w), A::F32(EPS), a(&rs_n), a(&xn_n), A::NullAddress, a(&fl_n)]),
    ]);
    assert_same(case, "rs", (&rs_o, &rs_n), t * 16);
    assert_same(case, "xn16", (&xn_o, &xn_n), t * 20480);
    assert_same(case, "norm flags", (&fl_o, &fl_n), FLAGS_LEN);
    NormOut { r_old, r_new, w, rs_o, rs_n, fl_n }
}

/// `mix_r` arguments over R, the row scales, gamma, g and the three mixed outputs; the fused flags word when `flags`.
fn mix_args([r, rs, w, g, mx, m16, mh]: [&DeviceBuffer<'_>; 7], flags: Option<&DeviceBuffer<'_>>) -> Vec<A> {
    let mut args = vec![a(r), a(rs), a(w), a(g), a(mx), a(m16), A::I64(T as i64), a(mh), A::NullAddress];
    args.extend(flags.map(a));
    args
}

/// Mix (uses the row scales of the norm phase); returns the staged flags.
fn mix_phase<'c>(rig: &GrRig<'c>, host: &Host, norm: &NormOut<'c>, case: usize) -> DeviceBuffer<'c> {
    let (c, t, gr, stage) = (rig.context, T, &rig.gr, &rig.stage);
    let g_dev = upload(c, &host.gb);
    let (mx_o, mx_n) = (zeros(c, t * 10240), zeros(c, t * 10240));
    let (m16_o, m16_n, mh_o, mh_n) = (zeros(c, t * 5120), zeros(c, t * 5120), zeros(c, t * 5120), zeros(c, t * 5120));
    let (fl2_o, fl2_n) = (zeros(c, FLAGS_LEN), zeros(c, FLAGS_LEN));
    let NormOut { r_old, r_new, w, rs_o, rs_n, .. } = norm;
    let rows = (t * 10240).div_ceil(256);
    let mix_old = mix_args([r_old, rs_o, w, &g_dev, &mx_o, &m16_o, &mh_o], None);
    let mix_new = mix_args([r_new, rs_n, w, &g_dev, &mx_n, &m16_n, &mh_n], Some(&fl2_n));
    rig.run(vec![
        (gr, 2, (t * 2560).div_ceil(256), 256, mix_old),
        (gr, 7, rows, 256, vec![a(r_old), a(rs_o), a(w), a(&g_dev), a(&fl2_o), A::I64(t as i64)]),
        (gr, 4, rows, 256, vec![a(&g_dev), a(&fl2_o), A::I64(10240), A::I64(t as i64), A::U32(3)]),
        (gr, 4, (t * 2560).div_ceil(256), 256, vec![a(&mx_o), a(&fl2_o), A::I64(2560), A::I64(t as i64), A::U32(5)]),
        (stage, 4, (t * 2560).div_ceil(256), 256, mix_new),
    ]);
    assert_same(case, "mixed", (&mx_o, &mx_n), t * 10240);
    assert_same(case, "mixed bf16", (&m16_o, &m16_n), t * 5120);
    assert_same(case, "mixed f16", (&mh_o, &mh_n), t * 5120);
    assert_same(case, "mix flags", (&fl2_o, &fl2_n), FLAGS_LEN);
    fl2_n
}

/// Fused write + next norm arguments over R, bo, the injection, gamma, the row scales and xn16; the fused flags word
/// when `flags`.
fn write_args([r, bo, inj, w, rs, xn]: [&DeviceBuffer<'_>; 6], flags: Option<&DeviceBuffer<'_>>) -> Vec<A> {
    let mut args = vec![a(r), a(bo), a(inj), A::I64(4), a(w), A::F32(EPS), a(rs), a(xn), A::NullAddress];
    args.extend(flags.map(a));
    args
}

/// Fused write + next norm; returns the staged flags and the uploaded bo and injection the plain write reuses.
fn write_phase<'c>(
    rig: &GrRig<'c>,
    host: &Host,
    w: &DeviceBuffer<'c>,
    case: usize,
) -> (DeviceBuffer<'c>, DeviceBuffer<'c>, DeviceBuffer<'c>) {
    let (c, t, gr, stage) = (rig.context, T, &rig.gr, &rig.stage);
    let (rw_o, rw_n) = (upload(c, &host.rb), upload(c, &host.rb));
    let (bo_d, inj_d) = (upload(c, &host.bob), upload(c, &host.injb));
    let (rs2_o, rs2_n, xn2_o, xn2_n) = (zeros(c, t * 16), zeros(c, t * 16), zeros(c, t * 20480), zeros(c, t * 20480));
    let (fl3_o, fl3_n) = (zeros(c, FLAGS_LEN), zeros(c, FLAGS_LEN));
    let rows = (t * 10240).div_ceil(256);
    let write_old = write_args([&rw_o, &bo_d, &inj_d, w, &rs2_o, &xn2_o], None);
    let write_new = write_args([&rw_n, &bo_d, &inj_d, w, &rs2_n, &xn2_n], Some(&fl3_n));
    rig.run(vec![
        (gr, 8, t * 4, 256, write_old),
        (gr, 4, rows, 256, vec![a(&rw_o), a(&fl3_o), A::I64(10240), A::I64(t as i64), A::U32(7)]),
        (gr, 5, rows, 256, vec![a(&rw_o), a(&rs2_o), a(w), a(&fl3_o), A::I64(t as i64)]),
        (stage, 5, t * 4, 256, write_new),
    ]);
    assert_same(case, "R after fused write", (&rw_o, &rw_n), t * 40960);
    assert_same(case, "rs after write", (&rs2_o, &rs2_n), t * 16);
    assert_same(case, "xn16 after write", (&xn2_o, &xn2_n), t * 20480);
    assert_same(case, "write flags", (&fl3_o, &fl3_n), FLAGS_LEN);
    (fl3_n, bo_d, inj_d)
}

/// Plain write; returns the staged flags.
fn plain_write_phase<'c>(
    rig: &GrRig<'c>,
    host: &Host,
    (bo_d, inj_d): (&DeviceBuffer<'c>, &DeviceBuffer<'c>),
    case: usize,
) -> DeviceBuffer<'c> {
    let (c, t, gr, stage) = (rig.context, T, &rig.gr, &rig.stage);
    let (rp_o, rp_n) = (upload(c, &host.rb), upload(c, &host.rb));
    let (fl4_o, fl4_n) = (zeros(c, FLAGS_LEN), zeros(c, FLAGS_LEN));
    let rows = (t * 10240).div_ceil(256);
    rig.run(vec![
        (gr, 3, rows, 256, vec![a(&rp_o), a(bo_d), a(inj_d), A::I64(4), A::I64(t as i64)]),
        (gr, 4, rows, 256, vec![a(&rp_o), a(&fl4_o), A::I64(10240), A::I64(t as i64), A::U32(7)]),
        (stage, 6, rows, 256, vec![a(&rp_n), a(bo_d), a(inj_d), A::I64(4), A::I64(t as i64), a(&fl4_n)]),
    ]);
    assert_same(case, "R after write", (&rp_o, &rp_n), t * 40960);
    assert_same(case, "plain write flags", (&fl4_o, &fl4_n), FLAGS_LEN);
    fl4_n
}
