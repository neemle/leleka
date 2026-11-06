//! Tests of prefill_stage_gdn_gpu by topic (moved out of the test file by STRA-338):
//! gdn_recurrence_equals_the_original_bit_for_bit, gdn_recurrence_kh_equals_the_original_bit_for_bit.

#[allow(unused_imports)]
use super::*;

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_recurrence_equals_the_original_bit_for_bit() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let batch = context.gdn_prefill_batch_for_prompt(2048).expect("gdn batch");
    let funcs = batch.functions.as_ref().expect("functions");
    let old = Old { context: &context, stream, funcs };
    let guard = context.enter().expect("enter");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    let mut rng = Rng(0xfeedfacecafebeef);
    let state_len = 128 * 48 * 128;
    for (case, t) in [(0, 1usize), (1, 7), (2, 200), (3, 1500), (4, 200)] {
        let mut state: Vec<f32> = (0..state_len).map(|_| rng.f(0.05)).collect();
        // q/k rows are L2-normalised in the real chain; keep them O(1/sqrt(S)) so the state stays bounded over the
        // chunk
        let mut h: Vec<f32> = (0..t * 10240).map(|_| rng.f(0.2)).collect();
        let gate: Vec<f32> = (0..t * 48).map(|_| -rng.f(0.6).abs()).collect();
        let beta: Vec<f32> = (0..t * 48).map(|_| (rng.f(0.5) + 0.5).abs()).collect();
        if case == 4 {
            // a state that overflows: both kernels must raise the witness
            state[1234] = 3.0e38;
            h[5 * 10240 + 4096 + 300] = 3.0e38;
        }
        let (sin, h_d, gate_d, beta_d) = (
            upload(&context, &f32_bytes(&state)),
            upload(&context, &f32_bytes(&h)),
            upload(&context, &f32_bytes(&gate)),
            upload(&context, &f32_bytes(&beta)),
        );
        let (sout_o, sout_n) =
            (upload(&context, &vec![0u8; state_len * 4]), upload(&context, &vec![0u8; state_len * 4]));
        let (oc_o, oc_n) = (upload(&context, &vec![0u8; t * 6144 * 4]), upload(&context, &vec![0u8; t * 6144 * 4]));
        let (wo, wn) = (upload(&context, &[0u8; 16]), upload(&context, &[0u8; 16]));
        old.run(vec![(
            Kernel::RecColsPipe,
            [192, 1, 1],
            [32, 4, 1],
            vec![
                ffi::KernelArg::Pointer(hd(&sin)),
                ffi::KernelArg::Pointer(hd(&sout_o)),
                ffi::KernelArg::Pointer(hd(&h_d)),
                ffi::KernelArg::Pointer(hd(&gate_d)),
                ffi::KernelArg::Pointer(hd(&beta_d)),
                ffi::KernelArg::Pointer(hd(&oc_o)),
                ffi::KernelArg::I64(t as i64),
                ffi::KernelArg::Pointer(hd(&wo)),
            ],
        )]);
        let guard = context.enter().expect("enter");
        let mut args = KernelArguments::new(vec![
            A::Address(hd(&sin)),
            A::Address(hd(&sout_n)),
            A::Address(hd(&h_d)),
            A::Address(hd(&gate_d)),
            A::Address(hd(&beta_d)),
            A::Address(hd(&oc_n)),
            A::I64(t as i64),
            A::Address(hd(&wn)),
        ]);
        let started = std::time::Instant::now();
        stage.launch(crate::prefill_stage::GDN_REC, 192, 128, stream, &mut args).expect("launch");
        context.driver.api.synchronize().expect("sync");
        let new_ms = started.elapsed().as_secs_f64() * 1e3;
        guard.finish().expect("finish");
        assert_eq!(download(&oc_o, t * 6144 * 4), download(&oc_n, t * 6144 * 4), "case {case} (t={t}): readout");
        assert_eq!(
            download(&sout_o, state_len * 4),
            download(&sout_n, state_len * 4),
            "case {case} (t={t}): next state"
        );
        assert_eq!(words(&wo, 1), words(&wn, 1), "case {case}: state witness");
        // timing of both, drained
        let started = std::time::Instant::now();
        old.run(vec![(
            Kernel::RecColsPipe,
            [192, 1, 1],
            [32, 4, 1],
            vec![
                ffi::KernelArg::Pointer(hd(&sin)),
                ffi::KernelArg::Pointer(hd(&sout_o)),
                ffi::KernelArg::Pointer(hd(&h_d)),
                ffi::KernelArg::Pointer(hd(&gate_d)),
                ffi::KernelArg::Pointer(hd(&beta_d)),
                ffi::KernelArg::Pointer(hd(&oc_o)),
                ffi::KernelArg::I64(t as i64),
                ffi::KernelArg::Pointer(hd(&wo)),
            ],
        )]);
        let old_ms = started.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "PREFILL-GDN rec case {case} t={t}: equal (state {} floats, witness {:?}); \
             original {old_ms:.3} ms, new {new_ms:.3} ms",
            state_len,
            words(&wn, 1)
        );
    }
}

/// Row 2.4 (upstream 4e69f974): the recurrence with one thread for the three value heads of a key head
/// (`leleka_prefill_gdn_rec_kh`, grid 64 x 128) equals the Original's `gdn_rec_cols_pipe` (state out, readout,
/// witness) bit for bit, for token counts around the staging block (8) and the real chunk sizes, with a state that
/// overflows; and the timing of the three
/// recurrences on warm data (`PREFILL-GDN rec-kh timing`).
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_recurrence_kh_equals_the_original_bit_for_bit() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(10usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let batch = context.gdn_prefill_batch_for_prompt(2048).expect("gdn batch");
    let funcs = batch.functions.as_ref().expect("functions");
    let old = Old { context: &context, stream, funcs };
    let guard = context.enter().expect("enter");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    let mut rng = Rng(0x0badc0ffee0ddf00);
    let state_len = 128 * 48 * 128;
    // (token count, variant): 0 clean, 1 an infinite state value, 2 a NaN in the input, 3 products that overflow
    for (case, (t, variant)) in [
        (1usize, 0u8),
        (2, 0),
        (7, 0),
        (8, 0),
        (9, 0),
        (200, 0),
        (200, 1),
        (201, 2),
        (200, 3),
        (1500, 0),
        (2048, 0),
        (8192, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut state: Vec<f32> = (0..state_len).map(|_| rng.f(0.05)).collect();
        let mut h: Vec<f32> = (0..t * 10240).map(|_| rng.f(0.2)).collect();
        let gate: Vec<f32> = (0..t * 48).map(|_| -rng.f(0.6).abs()).collect();
        let beta: Vec<f32> = (0..t * 48).map(|_| (rng.f(0.5) + 0.5).abs()).collect();
        if variant == 1 {
            state[1234] = f32::INFINITY;
        }
        if variant == 3 {
            state[1234] = 3.0e38;
            h[5 * 10240 + 4096 + 300] = 3.0e38;
        }
        if variant == 2 {
            h[100 * 10240 + 2 * 2048 + 777] = f32::NAN;
        }
        let (sin, h_d, gate_d, beta_d) = (
            upload(&context, &f32_bytes(&state)),
            upload(&context, &f32_bytes(&h)),
            upload(&context, &f32_bytes(&gate)),
            upload(&context, &f32_bytes(&beta)),
        );
        let (sout_o, sout_k) =
            (upload(&context, &vec![0u8; state_len * 4]), upload(&context, &vec![0u8; state_len * 4]));
        let (oc_o, oc_k) = (upload(&context, &vec![0u8; t * 6144 * 4]), upload(&context, &vec![0u8; t * 6144 * 4]));
        let (wo, wk) = (upload(&context, &[0u8; 16]), upload(&context, &[0u8; 16]));
        let old_launch = |sout: &DeviceBuffer<'_>, oc: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>| {
            (
                Kernel::RecColsPipe,
                [192u32, 1, 1],
                [32u32, 4, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&sin)),
                    ffi::KernelArg::Pointer(hd(sout)),
                    ffi::KernelArg::Pointer(hd(&h_d)),
                    ffi::KernelArg::Pointer(hd(&gate_d)),
                    ffi::KernelArg::Pointer(hd(&beta_d)),
                    ffi::KernelArg::Pointer(hd(oc)),
                    ffi::KernelArg::I64(t as i64),
                    ffi::KernelArg::Pointer(hd(w)),
                ],
            )
        };
        let kh_args = |sout: &DeviceBuffer<'_>, oc: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>| {
            KernelArguments::new(vec![
                A::Address(hd(&sin)),
                A::Address(hd(sout)),
                A::Address(hd(&h_d)),
                A::Address(hd(&gate_d)),
                A::Address(hd(&beta_d)),
                A::Address(hd(oc)),
                A::I64(t as i64),
                A::Address(hd(w)),
            ])
        };
        old.run(vec![old_launch(&sout_o, &oc_o, &wo)]);
        let guard = context.enter().expect("enter");
        let mut args = kh_args(&sout_k, &oc_k, &wk);
        stage.launch(crate::prefill_stage::GDN_REC_KH, 64, 128, stream, &mut args).expect("launch kh");
        context.driver.api.synchronize().expect("sync");
        guard.finish().expect("finish");
        // compare the bytes as words: a NaN payload is a value too
        assert_eq!(
            download(&oc_o, t * 6144 * 4),
            download(&oc_k, t * 6144 * 4),
            "case {case} (t={t}, variant {variant}): readout"
        );
        assert_eq!(
            download(&sout_o, state_len * 4),
            download(&sout_k, state_len * 4),
            "case {case} (t={t}, variant {variant}): next state"
        );
        assert_eq!(words(&wo, 1), words(&wk, 1), "case {case}: state witness");
        let w = words(&wk, 1)[0];
        if variant == 1 || variant == 2 {
            assert_ne!(w, 0, "case {case}: the witness must be raised for a non-finite state / input");
        } else if variant == 0 {
            assert_eq!(w, 0, "case {case}: a clean chunk must not raise the witness");
        }
        if t >= 1500 && variant == 0 {
            // timing on warm data: 20 launches of each, drained once
            let reps = 20;
            let t0 = std::time::Instant::now();
            old.run((0..reps).map(|_| old_launch(&sout_o, &oc_o, &wo)).collect());
            let old_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let guard = context.enter().expect("enter");
            let mut keep = Vec::new();
            let t1b = std::time::Instant::now();
            for _ in 0..reps {
                let mut a = kh_args(&sout_k, &oc_k, &wk);
                stage.launch(crate::prefill_stage::GDN_REC_KH, 64, 128, stream, &mut a).expect("launch kh");
                keep.push(a);
            }
            context.driver.api.synchronize().expect("sync");
            let kh_ms = t1b.elapsed().as_secs_f64() * 1e3 / reps as f64;
            let t2 = std::time::Instant::now();
            for _ in 0..reps {
                let mut a = kh_args(&sout_k, &oc_k, &wk);
                stage.launch(crate::prefill_stage::GDN_REC, 192, 128, stream, &mut a).expect("launch rec");
                keep.push(a);
            }
            context.driver.api.synchronize().expect("sync");
            let rec_ms = t2.elapsed().as_secs_f64() * 1e3 / reps as f64;
            guard.finish().expect("finish");
            eprintln!(
                "PREFILL-GDN rec-kh timing t={t}: original gdn_rec_cols_pipe {old_ms:.3} ms, \
                 leleka_prefill_gdn_rec {rec_ms:.3} ms, kh {kh_ms:.3} ms per launch (mean of {reps}, warm)"
            );
        }
        eprintln!(
            "PREFILL-GDN rec-kh case {case} t={t} variant {variant}: readout, state and witness ({w}) equal the \
             original"
        );
    }
}
