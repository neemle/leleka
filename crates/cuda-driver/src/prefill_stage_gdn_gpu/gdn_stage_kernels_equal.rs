//! Tests of prefill_stage_gdn_gpu by topic (moved out of the test file by STRA-338):
//! gdn_stage_kernels_equal_the_originals_bit_for_bit.

#[allow(unused_imports)]
use super::*;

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
        // row 2.4: the variant without the dead FP32 store writes the same y16 and status words and leaves y holding
        // the readout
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
