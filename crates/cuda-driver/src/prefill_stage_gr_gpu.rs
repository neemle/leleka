//! Model-free GPU proof that the GR kernels with their guards folded in (`leleka_prefill_gr_*`) equal the original
//! kernels followed by the separate guard kernels: identical outputs and identical flag words, on clean data and with a
//! non-finite R word, a non-finite gate word and an overflowing product. Enable with `LELEKA_PREFILL_STAGE_GPU=yes`.
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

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
    let t = 77usize;
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let rnd = |rng: &mut Rng, n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
    };
    let eps = 1e-6f32;

    // cases: clean, a non-finite R word, a non-finite gate word, an overflowing product
    for case in 0..4 {
        let mut r = rnd(&mut rng, t * 10240, 3.0);
        let gamma = rnd(&mut rng, 10240, 2.0);
        let mut g = rnd(&mut rng, t * 10240, 4.0);
        let bo = rnd(&mut rng, t * 2560, 1.0);
        let inj = rnd(&mut rng, t * 4, 2.0);
        match case {
            1 => r[5 * 10240 + 777] = f32::INFINITY,
            2 => g[9 * 10240 + 3000] = f32::NAN,
            3 => r[11 * 10240 + 100] = 3.0e38,
            _ => {}
        }
        let flags_len = t * 8 * 4;
        let (rb, wb, gb, bob, injb) =
            (f32_bytes(&r), f32_bytes(&gamma), f32_bytes(&g), f32_bytes(&bo), f32_bytes(&inj));
        let mk = |n: usize| upload(&context, &vec![0u8; n]);

        // ---- norm
        let (r_old, r_new) = (upload(&context, &rb), upload(&context, &rb));
        let w = upload(&context, &wb);
        let (rs_o, rs_n, xn_o, xn_n, fl_o, fl_n) =
            (mk(t * 16), mk(t * 16), mk(t * 20480), mk(t * 20480), mk(flags_len), mk(flags_len));
        run_all(
            &context,
            &workspace,
            vec![
                (
                    &gr,
                    0,
                    t * 4,
                    256,
                    vec![
                        A::Address(h(&r_old)),
                        A::Address(h(&w)),
                        A::F32(eps),
                        A::Address(h(&rs_o)),
                        A::Address(h(&xn_o)),
                        A::NullAddress,
                    ],
                ),
                (
                    &gr,
                    5,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&r_old)),
                        A::Address(h(&rs_o)),
                        A::Address(h(&w)),
                        A::Address(h(&fl_o)),
                        A::I64(t as i64),
                    ],
                ),
                (
                    &stage,
                    3,
                    t * 4,
                    256,
                    vec![
                        A::Address(h(&r_new)),
                        A::Address(h(&w)),
                        A::F32(eps),
                        A::Address(h(&rs_n)),
                        A::Address(h(&xn_n)),
                        A::NullAddress,
                        A::Address(h(&fl_n)),
                    ],
                ),
            ],
        );
        assert_eq!(download(&rs_o)[..t * 16], download(&rs_n)[..t * 16], "case {case}: rs");
        assert_eq!(download(&xn_o)[..t * 20480], download(&xn_n)[..t * 20480], "case {case}: xn16");
        assert_eq!(download(&fl_o)[..flags_len], download(&fl_n)[..flags_len], "case {case}: norm flags");

        // ---- mix (uses the rs above)
        let g_dev = upload(&context, &gb);
        let (mx_o, mx_n, m16_o, m16_n, mh_o, mh_n) =
            (mk(t * 10240), mk(t * 10240), mk(t * 5120), mk(t * 5120), mk(t * 5120), mk(t * 5120));
        let (fl2_o, fl2_n) = (mk(flags_len), mk(flags_len));
        run_all(
            &context,
            &workspace,
            vec![
                (
                    &gr,
                    2,
                    (t * 2560).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&r_old)),
                        A::Address(h(&rs_o)),
                        A::Address(h(&w)),
                        A::Address(h(&g_dev)),
                        A::Address(h(&mx_o)),
                        A::Address(h(&m16_o)),
                        A::I64(t as i64),
                        A::Address(h(&mh_o)),
                        A::NullAddress,
                    ],
                ),
                (
                    &gr,
                    7,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&r_old)),
                        A::Address(h(&rs_o)),
                        A::Address(h(&w)),
                        A::Address(h(&g_dev)),
                        A::Address(h(&fl2_o)),
                        A::I64(t as i64),
                    ],
                ),
                (
                    &gr,
                    4,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![A::Address(h(&g_dev)), A::Address(h(&fl2_o)), A::I64(10240), A::I64(t as i64), A::U32(3)],
                ),
                (
                    &gr,
                    4,
                    (t * 2560).div_ceil(256),
                    256,
                    vec![A::Address(h(&mx_o)), A::Address(h(&fl2_o)), A::I64(2560), A::I64(t as i64), A::U32(5)],
                ),
                (
                    &stage,
                    4,
                    (t * 2560).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&r_new)),
                        A::Address(h(&rs_n)),
                        A::Address(h(&w)),
                        A::Address(h(&g_dev)),
                        A::Address(h(&mx_n)),
                        A::Address(h(&m16_n)),
                        A::I64(t as i64),
                        A::Address(h(&mh_n)),
                        A::NullAddress,
                        A::Address(h(&fl2_n)),
                    ],
                ),
            ],
        );
        assert_eq!(download(&mx_o)[..t * 10240], download(&mx_n)[..t * 10240], "case {case}: mixed");
        assert_eq!(download(&m16_o)[..t * 5120], download(&m16_n)[..t * 5120], "case {case}: mixed bf16");
        assert_eq!(download(&mh_o)[..t * 5120], download(&mh_n)[..t * 5120], "case {case}: mixed f16");
        assert_eq!(download(&fl2_o)[..flags_len], download(&fl2_n)[..flags_len], "case {case}: mix flags");

        // ---- fused write + next norm
        let (rw_o, rw_n) = (upload(&context, &rb), upload(&context, &rb));
        let (bo_d, inj_d) = (upload(&context, &bob), upload(&context, &injb));
        let (rs2_o, rs2_n, xn2_o, xn2_n, fl3_o, fl3_n) =
            (mk(t * 16), mk(t * 16), mk(t * 20480), mk(t * 20480), mk(flags_len), mk(flags_len));
        run_all(
            &context,
            &workspace,
            vec![
                (
                    &gr,
                    8,
                    t * 4,
                    256,
                    vec![
                        A::Address(h(&rw_o)),
                        A::Address(h(&bo_d)),
                        A::Address(h(&inj_d)),
                        A::I64(4),
                        A::Address(h(&w)),
                        A::F32(eps),
                        A::Address(h(&rs2_o)),
                        A::Address(h(&xn2_o)),
                        A::NullAddress,
                    ],
                ),
                (
                    &gr,
                    4,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![A::Address(h(&rw_o)), A::Address(h(&fl3_o)), A::I64(10240), A::I64(t as i64), A::U32(7)],
                ),
                (
                    &gr,
                    5,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&rw_o)),
                        A::Address(h(&rs2_o)),
                        A::Address(h(&w)),
                        A::Address(h(&fl3_o)),
                        A::I64(t as i64),
                    ],
                ),
                (
                    &stage,
                    5,
                    t * 4,
                    256,
                    vec![
                        A::Address(h(&rw_n)),
                        A::Address(h(&bo_d)),
                        A::Address(h(&inj_d)),
                        A::I64(4),
                        A::Address(h(&w)),
                        A::F32(eps),
                        A::Address(h(&rs2_n)),
                        A::Address(h(&xn2_n)),
                        A::NullAddress,
                        A::Address(h(&fl3_n)),
                    ],
                ),
            ],
        );
        assert_eq!(download(&rw_o)[..t * 40960], download(&rw_n)[..t * 40960], "case {case}: R after fused write");
        assert_eq!(download(&rs2_o)[..t * 16], download(&rs2_n)[..t * 16], "case {case}: rs after write");
        assert_eq!(download(&xn2_o)[..t * 20480], download(&xn2_n)[..t * 20480], "case {case}: xn16 after write");
        assert_eq!(download(&fl3_o)[..flags_len], download(&fl3_n)[..flags_len], "case {case}: write flags");

        // ---- plain write
        let (rp_o, rp_n) = (upload(&context, &rb), upload(&context, &rb));
        let (fl4_o, fl4_n) = (mk(flags_len), mk(flags_len));
        run_all(
            &context,
            &workspace,
            vec![
                (
                    &gr,
                    3,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&rp_o)),
                        A::Address(h(&bo_d)),
                        A::Address(h(&inj_d)),
                        A::I64(4),
                        A::I64(t as i64),
                    ],
                ),
                (
                    &gr,
                    4,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![A::Address(h(&rp_o)), A::Address(h(&fl4_o)), A::I64(10240), A::I64(t as i64), A::U32(7)],
                ),
                (
                    &stage,
                    6,
                    (t * 10240).div_ceil(256),
                    256,
                    vec![
                        A::Address(h(&rp_n)),
                        A::Address(h(&bo_d)),
                        A::Address(h(&inj_d)),
                        A::I64(4),
                        A::I64(t as i64),
                        A::Address(h(&fl4_n)),
                    ],
                ),
            ],
        );
        assert_eq!(download(&rp_o)[..t * 40960], download(&rp_n)[..t * 40960], "case {case}: R after write");
        assert_eq!(download(&fl4_o)[..flags_len], download(&fl4_n)[..flags_len], "case {case}: plain write flags");
        let raised = [&fl_n, &fl2_n, &fl3_n, &fl4_n].iter().any(|f| download(f).iter().any(|b| *b != 0));
        eprintln!("PREFILL-GR case {case}: outputs and flags equal (flags raised: {raised})");
        if case == 0 {
            assert!(!raised, "the clean case must raise nothing");
        } else if case < 3 {
            assert!(raised, "case {case} must raise a flag in both arms");
        }
    }
}

/// Timing only (row "256k prefill gap"): the three hyper-connection kernels of the prompt at the real chunk size (T = 8192 rows, a 335.5 MB residual
/// R) against the bytes they must move, as achieved GB/s. Prints `PREFILL-GR-TRAFFIC`. The RTX 5090's DRAM peak is 1.79 TB/s (about 1.5 TB/s is what a copy sustains).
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

#[path = "prefill_stage_gr_gpu/impl_rng.rs"]
mod impl_rng;
#[allow(unused_imports)]
use impl_rng::download;
#[allow(unused_imports)]
use impl_rng::f32_bytes;
#[allow(unused_imports)]
use impl_rng::h;
#[allow(unused_imports)]
use impl_rng::run_all;
#[allow(unused_imports)]
use impl_rng::upload;

#[path = "prefill_stage_gr_gpu/enable_types.rs"]
mod enable_types;
#[allow(unused_imports)]
use enable_types::ENABLE;
#[allow(unused_imports)]
use enable_types::Launch;
#[allow(unused_imports)]
use enable_types::Rng;
