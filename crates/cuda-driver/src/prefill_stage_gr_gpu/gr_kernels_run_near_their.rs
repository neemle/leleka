//! Tests of prefill_stage_gr_gpu by topic (moved out of the test file by STRA-338):
//! gr_kernels_run_near_their_traffic_floor_at_chunk_size.

#[allow(unused_imports)]
use super::*;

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
    let rnd = |rng: &mut Rng, n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
    };
    let (r, gamma, g, bo, inj) = (
        rnd(&mut rng, t * 10240, 3.0),
        rnd(&mut rng, 10240, 2.0),
        rnd(&mut rng, t * 10240, 4.0),
        rnd(&mut rng, t * 2560, 1.0),
        rnd(&mut rng, t * 4, 2.0),
    );
    let mk = |n: usize| upload(&context, &vec![0u8; n]);
    let (r_d, w_d, g_d, bo_d, inj_d) = (
        upload(&context, &f32_bytes(&r)),
        upload(&context, &f32_bytes(&gamma)),
        upload(&context, &f32_bytes(&g)),
        upload(&context, &f32_bytes(&bo)),
        upload(&context, &f32_bytes(&inj)),
    );
    let (rs, xn, mx, m16, mh, fl) =
        (mk(t * 16), mk(t * 20480), mk(t * 10240), mk(t * 5120), mk(t * 5120), mk(t * 8 * 4));
    let eps = 1e-6f32;
    let blas = workspace.blas().expect("blas");
    let time = |what: &str, bytes: f64, launch: &mut dyn FnMut()| {
        let guard = context.enter().expect("enter");
        launch();
        blas.synchronize().expect("sync");
        let started = std::time::Instant::now();
        for _ in 0..20 {
            launch();
        }
        blas.synchronize().expect("sync");
        let us = started.elapsed().as_secs_f64() * 1e6 / 20.0;
        guard.finish().expect("finish");
        eprintln!(
            "PREFILL-GR-TRAFFIC {what}: {us:.0} us per call, {:.0} MB moved, {:.2} TB/s",
            bytes / 1e6,
            bytes / us / 1e6
        );
    };
    let r_bytes = (t * 40960) as f64;
    let mut keep = Vec::new();
    let mut run = |index: usize, grid: usize, args: Vec<A>| {
        let mut a = KernelArguments::new(args);
        stage.launch(index, grid as u32, 256, blas.stream(), &mut a).expect("launch");
        keep.push(a);
    };
    time("norm_rs (R in, xn16 out)", r_bytes + (t * 20480) as f64, &mut || {
        run(
            3,
            t * 4,
            vec![
                A::Address(h(&r_d)),
                A::Address(h(&w_d)),
                A::F32(eps),
                A::Address(h(&rs)),
                A::Address(h(&xn)),
                A::NullAddress,
                A::Address(h(&fl)),
            ],
        )
    });
    time(
        "mix_r (R, g in; mixed f32 + bf16 + f16 out)",
        2.0 * r_bytes + (t * (10240 + 5120 + 5120)) as f64,
        &mut || {
            run(
                4,
                (t * 2560).div_ceil(256),
                vec![
                    A::Address(h(&r_d)),
                    A::Address(h(&rs)),
                    A::Address(h(&w_d)),
                    A::Address(h(&g_d)),
                    A::Address(h(&mx)),
                    A::Address(h(&m16)),
                    A::I64(t as i64),
                    A::Address(h(&mh)),
                    A::NullAddress,
                    A::Address(h(&fl)),
                ],
            )
        },
    );
    time(
        "write_norm_rs (R in+out, bo in, xn16 out)",
        2.0 * r_bytes + (t * 10240) as f64 + (t * 20480) as f64,
        &mut || {
            run(
                5,
                t * 4,
                vec![
                    A::Address(h(&r_d)),
                    A::Address(h(&bo_d)),
                    A::Address(h(&inj_d)),
                    A::I64(4),
                    A::Address(h(&w_d)),
                    A::F32(eps),
                    A::Address(h(&rs)),
                    A::Address(h(&xn)),
                    A::NullAddress,
                    A::Address(h(&fl)),
                ],
            )
        },
    );
}
