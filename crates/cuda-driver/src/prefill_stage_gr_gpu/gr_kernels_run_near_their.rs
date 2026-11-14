//! Tests of prefill_stage_gr_gpu by topic (moved out of the test file by STRA-338):
//! gr_kernels_run_near_their_traffic_floor_at_chunk_size.

use super::{A, Context, DeviceBuffer, ENABLE, KernelArguments, KernelModule, Rng, f32_bytes, h, upload};
use crate::ple_batch_ffi::LinearLaunch;

/// Timing only (row "256k prefill gap"): the three hyper-connection kernels of the prompt at the real chunk size
/// (T = 8192 rows, a 335.5 MB residual R) against the bytes they must move, as achieved GB/s. Prints
/// `PREFILL-GR-TRAFFIC`. The RTX 5090's DRAM peak is 1.79 TB/s (about 1.5 TB/s is what a copy sustains).
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gr_kernels_run_near_their_traffic_floor_at_chunk_size() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let guard = context.enter().expect("enter");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    let t = 8192usize;
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let b = traffic_buffers(&context, &mut rng, t);
    let mut timer = Timer { context: &context, blas: workspace.blas().expect("blas"), stage: &stage, keep: Vec::new() };
    let r_bytes = (t * 40960) as f64;
    time_norm(&mut timer, &b, (t, r_bytes));
    time_mix(&mut timer, &b, (t, r_bytes));
    time_write_norm(&mut timer, &b, (t, r_bytes));
}

fn rnd(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
}

/// The residual and its inputs at the chunk size, and the output buffers of the three kernels.
struct TrafficBuffers<'c> {
    r_d: DeviceBuffer<'c>,
    w_d: DeviceBuffer<'c>,
    g_d: DeviceBuffer<'c>,
    bo_d: DeviceBuffer<'c>,
    inj_d: DeviceBuffer<'c>,
    rs: DeviceBuffer<'c>,
    xn: DeviceBuffer<'c>,
    mx: DeviceBuffer<'c>,
    m16: DeviceBuffer<'c>,
    mh: DeviceBuffer<'c>,
    fl: DeviceBuffer<'c>,
}

fn traffic_buffers<'c>(context: &'c Context<'c>, rng: &mut Rng, t: usize) -> TrafficBuffers<'c> {
    let (r, gamma, g, bo, inj) = (
        rnd(rng, t * 10240, 3.0),
        rnd(rng, 10240, 2.0),
        rnd(rng, t * 10240, 4.0),
        rnd(rng, t * 2560, 1.0),
        rnd(rng, t * 4, 2.0),
    );
    let mk = |n: usize| upload(context, &vec![0u8; n]);
    TrafficBuffers {
        r_d: upload(context, &f32_bytes(&r)),
        w_d: upload(context, &f32_bytes(&gamma)),
        g_d: upload(context, &f32_bytes(&g)),
        bo_d: upload(context, &f32_bytes(&bo)),
        inj_d: upload(context, &f32_bytes(&inj)),
        rs: mk(t * 16),
        xn: mk(t * 20480),
        mx: mk(t * 10240),
        m16: mk(t * 5120),
        mh: mk(t * 5120),
        fl: mk(t * 8 * 4),
    }
}

/// Launches a stage kernel repeatedly on the workspace stream and reports the achieved bandwidth.
struct Timer<'a> {
    context: &'a Context<'a>,
    blas: &'a crate::ple_batch_ffi::Blas,
    stage: &'a KernelModule,
    keep: Vec<KernelArguments>,
}

impl Timer<'_> {
    fn launch(&mut self, (index, grid, args): (usize, usize, Vec<A>)) {
        let mut a = KernelArguments::new(args);
        self.stage.launch(index, LinearLaunch::new(grid as u32, 256, self.blas.stream()), &mut a).expect("launch");
        self.keep.push(a);
    }

    /// One warm-up launch, then 20 timed launches of `next()`.
    fn time(&mut self, what: &str, bytes: f64, mut next: impl FnMut() -> (usize, usize, Vec<A>)) {
        let guard = self.context.enter().expect("enter");
        self.launch(next());
        self.blas.synchronize().expect("sync");
        let started = std::time::Instant::now();
        for _ in 0..20 {
            self.launch(next());
        }
        self.blas.synchronize().expect("sync");
        let us = started.elapsed().as_secs_f64() * 1e6 / 20.0;
        guard.finish().expect("finish");
        eprintln!(
            "PREFILL-GR-TRAFFIC {what}: {us:.0} us per call, {:.0} MB moved, {:.2} TB/s",
            bytes / 1e6,
            bytes / us / 1e6
        );
    }
}

fn time_norm(timer: &mut Timer<'_>, b: &TrafficBuffers<'_>, (t, r_bytes): (usize, f64)) {
    let args = || {
        let args = vec![a(&b.r_d), a(&b.w_d), A::F32(EPS), a(&b.rs), a(&b.xn), A::NullAddress, a(&b.fl)];
        (3, t * 4, args)
    };
    timer.time("norm_rs (R in, xn16 out)", r_bytes + (t * 20480) as f64, args);
}

fn time_mix(timer: &mut Timer<'_>, b: &TrafficBuffers<'_>, (t, r_bytes): (usize, f64)) {
    let args = || {
        let args = vec![
            a(&b.r_d),
            a(&b.rs),
            a(&b.w_d),
            a(&b.g_d),
            a(&b.mx),
            a(&b.m16),
            A::I64(t as i64),
            a(&b.mh),
            A::NullAddress,
            a(&b.fl),
        ];
        (4, (t * 2560).div_ceil(256), args)
    };
    let bytes = 2.0 * r_bytes + (t * (10240 + 5120 + 5120)) as f64;
    timer.time("mix_r (R, g in; mixed f32 + bf16 + f16 out)", bytes, args);
}

fn time_write_norm(timer: &mut Timer<'_>, b: &TrafficBuffers<'_>, (t, r_bytes): (usize, f64)) {
    let args = || {
        let args = vec![
            a(&b.r_d),
            a(&b.bo_d),
            a(&b.inj_d),
            A::I64(4),
            a(&b.w_d),
            A::F32(EPS),
            a(&b.rs),
            a(&b.xn),
            A::NullAddress,
            a(&b.fl),
        ];
        (5, t * 4, args)
    };
    let bytes = 2.0 * r_bytes + (t * 10240) as f64 + (t * 20480) as f64;
    timer.time("write_norm_rs (R in+out, bo in, xn16 out)", bytes, args);
}

/// A device address argument.
fn a(b: &DeviceBuffer<'_>) -> A {
    A::Address(h(b))
}

const EPS: f32 = 1e-6;
