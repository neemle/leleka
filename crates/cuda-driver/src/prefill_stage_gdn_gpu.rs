//! Model-free GPU proof that the GDN kernels of `prefill_stage.cu` (element-parallel dequantization; convolution, L2
//! norm and output norm with their guards folded in) produce the same bits and the same status words as the Original's
//! kernels they replace. Enable with `LELEKA_PREFILL_STAGE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_stage_kernels_equal_the_originals_bit_for_bit() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = crate::Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let batch = context.gdn_prefill_batch_for_prompt(512).expect("gdn batch");
    let funcs = batch.functions.as_ref().expect("functions");
    let old = Old { context: &context, stream, funcs };
    let guard = context.enter().expect("enter");
    let stage = KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES).expect("stage module");
    guard.finish().expect("finish");
    let mut rng = Rng(0x1234567890abcdef);
    let t = 200usize; // four tiles, the last one partial

    // ------------------------------------------------------------------ dequantization, six formats
    for (format, k) in [
        (GdnNativeFormat::Q8_0, 2560usize),
        (GdnNativeFormat::Q4K, 2560),
        (GdnNativeFormat::Q5K, 2560),
        (GdnNativeFormat::Q6K, 2560),
        (GdnNativeFormat::Iq4Nl, 2560),
        (GdnNativeFormat::Iq4Xs, 2560),
    ] {
        let n = 100usize;
        let (elements, block_bytes) = format.block();
        let row_bytes = k / elements * block_bytes;
        let mut blocks = vec![0u8; n * row_bytes];
        blocks.iter_mut().for_each(|b| *b = rng.next() as u8);
        // finite f16 scale fields
        for block in blocks.chunks_mut(block_bytes) {
            let fields: &[usize] = match format {
                GdnNativeFormat::Q8_0 | GdnNativeFormat::Iq4Nl | GdnNativeFormat::Iq4Xs => &[0],
                GdnNativeFormat::Q4K | GdnNativeFormat::Q5K => &[0, 2],
                GdnNativeFormat::Q6K => &[208],
            };
            for f in fields {
                block[*f..*f + 2].copy_from_slice(&rng.f16().to_le_bytes());
            }
        }
        let weight = upload(&context, &blocks);
        let out_old = upload(&context, &vec![0u8; n * k * 2]);
        let out_new = upload(&context, &vec![0u8; n * k * 2]);
        let groups = (n * (k / 32)).div_ceil(256) as u32;
        old.run(vec![(
            format.kernel(),
            [groups, 1, 1],
            [256, 1, 1],
            vec![
                ffi::KernelArg::Pointer(hd(&weight)),
                ffi::KernelArg::I64(row_bytes as i64),
                ffi::KernelArg::I64(0),
                ffi::KernelArg::I64(n as i64),
                ffi::KernelArg::I64((k / 32) as i64),
                ffi::KernelArg::Pointer(hd(&out_old)),
            ],
        )]);
        let index = crate::prefill_stage::DEQUANT_FIRST
            + match format {
                GdnNativeFormat::Q8_0 => 0,
                GdnNativeFormat::Q4K => 1,
                GdnNativeFormat::Q5K => 2,
                GdnNativeFormat::Q6K => 3,
                GdnNativeFormat::Iq4Nl => 4,
                GdnNativeFormat::Iq4Xs => 5,
            };
        run_stage(
            &context,
            stream,
            &stage,
            vec![(
                index,
                (n * k).div_ceil(256) as u32,
                vec![
                    A::Address(hd(&weight)),
                    A::I64(row_bytes as i64),
                    A::I64((n * k) as i64),
                    A::I64((k / 32) as i64),
                    A::Address(hd(&out_new)),
                ],
            )],
        );
        assert_eq!(
            download(&out_old, n * k * 2),
            download(&out_new, n * k * 2),
            "{format:?}: dequantized FP16 weights"
        );
        eprintln!("PREFILL-GDN dequant {format:?}: {} FP16 values equal", n * k);
    }

    // ------------------------------------------------------------------ convolution + L2 + output norm
    for case in 0..4 {
        let hist = f32_bytes(&(0..10240 * 3).map(|_| rng.f(2.0)).collect::<Vec<_>>());
        let mut qkv: Vec<f32> = (0..t * 10240).map(|_| rng.f(3.0)).collect();
        let w = f32_bytes(&(0..10240 * 4).map(|_| rng.f(1.0)).collect::<Vec<_>>());
        match case {
            1 => qkv[150 * 10240 + 77] = f32::NAN,
            2 => qkv[3 * 10240 + 9000] = 3.0e38,
            _ => {}
        }
        let (hist_d, qkv_d, w_d) = (upload(&context, &hist), upload(&context, &f32_bytes(&qkv)), upload(&context, &w));
        let zero = vec![0u8; t * 10240 * 4];
        let (h_old, h_new) = (upload(&context, &zero), upload(&context, &zero));
        let status_old = upload(&context, &[0u8; 64]);
        let status_new = upload(&context, &[0u8; 64]);
        let word = |b: &DeviceBuffer<'_>, i: usize| hd(b).checked_subspan(64, i * 4, 4).expect("word");
        let scan = |data: &DeviceBuffer<'_>, count: usize, slot: usize| {
            (
                Kernel::FiniteF32,
                linear(count).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(data)),
                    ffi::KernelArg::Pointer(word(&status_old, slot)),
                    ffi::KernelArg::U32(count as u32),
                ],
            )
        };
        old.run(vec![
            (
                Kernel::ConvTiled,
                [80, t.div_ceil(64) as u32, 1],
                [128, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&hist_d)),
                    ffi::KernelArg::Pointer(hd(&qkv_d)),
                    ffi::KernelArg::Pointer(hd(&w_d)),
                    ffi::KernelArg::Pointer(hd(&h_old)),
                    ffi::KernelArg::I64(t as i64),
                ],
            ),
            scan(&qkv_d, t * 10240, 0),
            scan(&h_old, t * 10240, 1),
        ]);
        run_stage(
            &context,
            stream,
            &stage,
            vec![(
                crate::prefill_stage::GDN_CONV_TILED,
                40 * t.div_ceil(64) as u32,
                vec![
                    A::Address(hd(&hist_d)),
                    A::Address(hd(&qkv_d)),
                    A::Address(hd(&w_d)),
                    A::Address(hd(&h_new)),
                    A::I64(t as i64),
                    A::Address(word(&status_new, 0)),
                    A::Address(word(&status_new, 1)),
                ],
            )],
        );
        assert_eq!(download(&h_old, t * 10240 * 4), download(&h_new, t * 10240 * 4), "case {case}: conv output");
        assert_eq!(words(&status_old, 2), words(&status_new, 2), "case {case}: conv status words (qkv, conv)");

        // L2 over the first 4096 channels of every row, in place
        let eps = 1e-6f32;
        let status_l2_old = upload(&context, &[0u8; 64]);
        let status_l2_new = upload(&context, &[0u8; 64]);
        old.run(vec![
            (
                Kernel::L2,
                [32, t as u32, 1],
                [128, 1, 1],
                vec![ffi::KernelArg::Pointer(hd(&h_old)), ffi::KernelArg::F32(eps)],
            ),
            (
                Kernel::FiniteF32,
                linear(t * 10240).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&h_old)),
                    ffi::KernelArg::Pointer(hd(&status_l2_old)),
                    ffi::KernelArg::U32((t * 10240) as u32),
                ],
            ),
        ]);
        run_stage(
            &context,
            stream,
            &stage,
            vec![(
                crate::prefill_stage::GDN_L2,
                (32 * t).div_ceil(2) as u32,
                vec![A::Address(hd(&h_new)), A::F32(eps), A::I64(t as i64), A::Address(hd(&status_l2_new))],
            )],
        );
        assert_eq!(download(&h_old, t * 10240 * 4), download(&h_new, t * 10240 * 4), "case {case}: L2 output");
        // the original scans the whole row (including the V channels the convolution guard already covers)
        assert_eq!(words(&status_l2_old, 1), words(&status_l2_new, 1), "case {case}: L2 status");

        // output norm
        let z: Vec<f32> = (0..t * 6144).map(|_| rng.f(4.0)).collect();
        let mut oc: Vec<f32> = (0..t * 6144).map(|_| rng.f(2.0)).collect();
        let gamma: Vec<f32> = (0..128).map(|_| rng.f(1.5)).collect();
        match case {
            1 => oc[10 * 6144 + 5] = f32::INFINITY,
            2 => oc[199 * 6144 + 6143] = 3.0e38,
            _ => {}
        }
        let (z_d, g_d) = (upload(&context, &f32_bytes(&z)), upload(&context, &f32_bytes(&gamma)));
        let (y_old, y_new) = (upload(&context, &f32_bytes(&oc)), upload(&context, &f32_bytes(&oc)));
        let (yh_old, yh_new) = (upload(&context, &vec![0u8; t * 6144 * 2]), upload(&context, &vec![0u8; t * 6144 * 2]));
        let (so, sn) = (upload(&context, &[0u8; 64]), upload(&context, &[0u8; 64]));
        let wo = |i: usize| word(&so, i);
        old.run(vec![
            (
                Kernel::FiniteF32,
                linear(t * 6144).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&y_old)),
                    ffi::KernelArg::Pointer(wo(1)),
                    ffi::KernelArg::U32((t * 6144) as u32),
                ],
            ),
            (
                Kernel::OutNorm,
                [t as u32, 48, 1],
                [128, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&z_d)),
                    ffi::KernelArg::Pointer(hd(&g_d)),
                    ffi::KernelArg::F32(eps),
                    ffi::KernelArg::Pointer(hd(&y_old)),
                    ffi::KernelArg::Pointer(hd(&yh_old)),
                ],
            ),
            (
                Kernel::FiniteF32,
                linear(t * 6144).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&y_old)),
                    ffi::KernelArg::Pointer(wo(2)),
                    ffi::KernelArg::U32((t * 6144) as u32),
                ],
            ),
            (
                Kernel::FiniteF16,
                linear(t * 6144).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&yh_old)),
                    ffi::KernelArg::Pointer(wo(3)),
                    ffi::KernelArg::U32((t * 6144) as u32),
                ],
            ),
            (
                Kernel::FiniteF32,
                linear(t * 6144).unwrap().0,
                [256, 1, 1],
                vec![
                    ffi::KernelArg::Pointer(hd(&z_d)),
                    ffi::KernelArg::Pointer(wo(0)),
                    ffi::KernelArg::U32((t * 6144) as u32),
                ],
            ),
        ]);
        run_stage(
            &context,
            stream,
            &stage,
            vec![(
                crate::prefill_stage::GDN_OUT_NORM,
                (48 * t).div_ceil(2) as u32,
                vec![
                    A::Address(hd(&z_d)),
                    A::Address(hd(&g_d)),
                    A::F32(eps),
                    A::Address(hd(&y_new)),
                    A::Address(hd(&yh_new)),
                    A::I64(t as i64),
                    A::Address(word(&sn, 0)),
                    A::Address(word(&sn, 1)),
                    A::Address(word(&sn, 2)),
                    A::Address(word(&sn, 3)),
                ],
            )],
        );
        assert_eq!(download(&y_old, t * 6144 * 4), download(&y_new, t * 6144 * 4), "case {case}: y");
        assert_eq!(download(&yh_old, t * 6144 * 2), download(&yh_new, t * 6144 * 2), "case {case}: y16");
        assert_eq!(words(&so, 4), words(&sn, 4), "case {case}: out-norm status words (z, readout, y, y16)");
        // row 2.4: the variant without the dead FP32 store writes the same y16 and status words and leaves y holding the readout
        let (y_ns, yh_ns, sns) = (
            upload(&context, &f32_bytes(&oc)),
            upload(&context, &vec![0u8; t * 6144 * 2]),
            upload(&context, &[0u8; 64]),
        );
        run_stage(
            &context,
            stream,
            &stage,
            vec![(
                crate::prefill_stage::GDN_OUT_NORM_Y16,
                (48 * t).div_ceil(2) as u32,
                vec![
                    A::Address(hd(&z_d)),
                    A::Address(hd(&g_d)),
                    A::F32(eps),
                    A::Address(hd(&y_ns)),
                    A::Address(hd(&yh_ns)),
                    A::I64(t as i64),
                    A::Address(word(&sns, 0)),
                    A::Address(word(&sns, 1)),
                    A::Address(word(&sns, 2)),
                    A::Address(word(&sns, 3)),
                ],
            )],
        );
        assert_eq!(
            download(&yh_old, t * 6144 * 2),
            download(&yh_ns, t * 6144 * 2),
            "case {case}: y16 of the no-store variant"
        );
        assert_eq!(words(&so, 4), words(&sns, 4), "case {case}: status words of the no-store variant");
        assert_eq!(
            download(&y_ns, t * 6144 * 4),
            f32_bytes(&oc),
            "case {case}: the no-store variant leaves y untouched"
        );
        eprintln!(
            "PREFILL-GDN case {case}: conv/L2/out-norm equal; statuses conv {:?} l2 {:?} norm {:?}",
            words(&status_new, 2),
            words(&status_l2_new, 1),
            words(&sn, 4)
        );
    }
}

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
        // q/k rows are L2-normalised in the real chain; keep them O(1/sqrt(S)) so the state stays bounded over the chunk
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
            "PREFILL-GDN rec case {case} t={t}: equal (state {} floats, witness {:?}); original {old_ms:.3} ms, new {new_ms:.3} ms",
            state_len,
            words(&wn, 1)
        );
    }
}

/// Row 2.4 (upstream 4e69f974): the recurrence with one thread for the three value heads of a key head
/// (`leleka_prefill_gdn_rec_kh`, grid 64 x 128) equals the Original's `gdn_rec_cols_pipe` (state out, readout, witness) bit for bit,
/// for token counts around the staging block (8) and the real chunk sizes, with a state that overflows; and the timing of the three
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
                "PREFILL-GDN rec-kh timing t={t}: original gdn_rec_cols_pipe {old_ms:.3} ms, leleka_prefill_gdn_rec {rec_ms:.3} ms, kh {kh_ms:.3} ms per launch (mean of {reps}, warm)"
            );
        }
        eprintln!(
            "PREFILL-GDN rec-kh case {case} t={t} variant {variant}: readout, state and witness ({w}) equal the original"
        );
    }
}

#[path = "prefill_stage_gdn_gpu/impl_rng.rs"]
mod impl_rng;
#[allow(unused_imports)]
use impl_rng::download;
#[allow(unused_imports)]
use impl_rng::f32_bytes;
#[allow(unused_imports)]
use impl_rng::hd;
#[allow(unused_imports)]
use impl_rng::run_stage;
#[allow(unused_imports)]
use impl_rng::upload;
#[allow(unused_imports)]
use impl_rng::words;

#[path = "prefill_stage_gdn_gpu/enable_types.rs"]
mod enable_types;
#[allow(unused_imports)]
use enable_types::ENABLE;
#[allow(unused_imports)]
use enable_types::Old;
#[allow(unused_imports)]
use enable_types::Rng;
