//! Tests of prefill_stage_gdn_gpu by topic (moved out of the test file by STRA-338):
//! gdn_stage_kernels_equal_the_originals_bit_for_bit.

#[allow(unused_imports)]
use super::gdn_recurrence_equals_the_original::{Rig, with_rig};
use super::*;

/// Token rows of the convolution and norm cases: four tiles, the last one partial.
const T: usize = 200;
/// The epsilon of the L2 and output norms.
const EPS: f32 = 1e-6;

type OldLaunch = (Kernel, [u32; 3], [u32; 3], Vec<ffi::KernelArg>);

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn gdn_stage_kernels_equal_the_originals_bit_for_bit() {
    with_rig(6usize << 30, 512, |rig| {
        let mut rng = Rng(0x1234567890abcdef);
        // ---------------------------------------------------------------- dequantization, six formats
        for (format, k) in [
            (GdnNativeFormat::Q8_0, 2560usize),
            (GdnNativeFormat::Q4K, 2560),
            (GdnNativeFormat::Q5K, 2560),
            (GdnNativeFormat::Q6K, 2560),
            (GdnNativeFormat::Iq4Nl, 2560),
            (GdnNativeFormat::Iq4Xs, 2560),
        ] {
            dequant_format(rig, &mut rng, format, k);
        }
        // ---------------------------------------------------------------- convolution + L2 + output norm
        for case in 0..4 {
            stage_case(rig, &mut rng, case);
        }
    });
}

// ---------------------------------------------------------------------- dequantization

/// Random blocks of `n` rows with finite f16 scale fields.
fn dequant_blocks(
    rng: &mut Rng,
    format: GdnNativeFormat,
    (n, row_bytes, block_bytes): (usize, usize, usize),
) -> Vec<u8> {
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
    blocks
}

/// The Original's element-parallel dequantization of `n` rows of `k` values.
fn dequant_old_launch(
    format: GdnNativeFormat,
    (weight, out): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    (n, k, row_bytes): (usize, usize, usize),
) -> OldLaunch {
    let groups = (n * (k / 32)).div_ceil(256) as u32;
    let args = vec![
        ffi::KernelArg::Pointer(hd(weight)),
        ffi::KernelArg::I64(row_bytes as i64),
        ffi::KernelArg::I64(0),
        ffi::KernelArg::I64(n as i64),
        ffi::KernelArg::I64((k / 32) as i64),
        ffi::KernelArg::Pointer(hd(out)),
    ];
    (format.kernel(), [groups, 1, 1], [256, 1, 1], args)
}

/// The staged dequantization of `n` rows of `k` values: the stage entry index, the grid and the arguments.
fn dequant_new_launch(
    format: GdnNativeFormat,
    (weight, out): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    (n, k, row_bytes): (usize, usize, usize),
) -> (usize, u32, Vec<A>) {
    let index = crate::prefill_stage::DEQUANT_FIRST
        + match format {
            GdnNativeFormat::Q8_0 => 0,
            GdnNativeFormat::Q4K => 1,
            GdnNativeFormat::Q5K => 2,
            GdnNativeFormat::Q6K => 3,
            GdnNativeFormat::Iq4Nl => 4,
            GdnNativeFormat::Iq4Xs => 5,
        };
    let args = vec![
        A::Address(hd(weight)),
        A::I64(row_bytes as i64),
        A::I64((n * k) as i64),
        A::I64((k / 32) as i64),
        A::Address(hd(out)),
    ];
    (index, (n * k).div_ceil(256) as u32, args)
}

/// One format: the dequantized FP16 weights of the staged kernel equal the Original's.
fn dequant_format(rig: &Rig<'_>, rng: &mut Rng, format: GdnNativeFormat, k: usize) {
    let context = rig.context;
    let n = 100usize;
    let (elements, block_bytes) = format.block();
    let row_bytes = k / elements * block_bytes;
    let blocks = dequant_blocks(rng, format, (n, row_bytes, block_bytes));
    let weight = upload(context, &blocks);
    let out_old = upload(context, &vec![0u8; n * k * 2]);
    let out_new = upload(context, &vec![0u8; n * k * 2]);
    rig.old.run(vec![dequant_old_launch(format, (&weight, &out_old), (n, k, row_bytes))]);
    let launch = dequant_new_launch(format, (&weight, &out_new), (n, k, row_bytes));
    run_stage(context, rig.stream, &rig.stage, vec![launch]);
    assert_eq!(download(&out_old, n * k * 2), download(&out_new, n * k * 2), "{format:?}: dequantized FP16 weights");
    eprintln!("PREFILL-GDN dequant {format:?}: {} FP16 values equal", n * k);
}

// ---------------------------------------------------------------------- convolution, L2 and output norm

/// The word `i` of a 64-byte status buffer.
fn status_word(b: &DeviceBuffer<'_>, i: usize) -> ffi::BufferHandle {
    hd(b).checked_subspan(64, i * 4, 4).expect("word")
}

/// The Original's finiteness scan of `count` words of `data` into status word `slot`.
fn scan_launch(data: &DeviceBuffer<'_>, status: &DeviceBuffer<'_>, count: usize, slot: usize) -> OldLaunch {
    let args = vec![
        ffi::KernelArg::Pointer(hd(data)),
        ffi::KernelArg::Pointer(status_word(status, slot)),
        ffi::KernelArg::U32(count as u32),
    ];
    (Kernel::FiniteF32, linear(count).unwrap().0, [256, 1, 1], args)
}

/// What the L2 and output-norm stages read: the convolution outputs of the Original and the staged kernel.
struct ConvOut<'c> {
    h_old: DeviceBuffer<'c>,
    h_new: DeviceBuffer<'c>,
    status_new: DeviceBuffer<'c>,
}

/// Conv history, a `case`-dependent QKV (0 clean, 1 a NaN, 2 an overflow) and the conv weights.
fn conv_inputs(rng: &mut Rng, case: usize) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let hist = f32_bytes(&(0..10240 * 3).map(|_| rng.f(2.0)).collect::<Vec<_>>());
    let mut qkv: Vec<f32> = (0..T * 10240).map(|_| rng.f(3.0)).collect();
    let w = f32_bytes(&(0..10240 * 4).map(|_| rng.f(1.0)).collect::<Vec<_>>());
    match case {
        1 => qkv[150 * 10240 + 77] = f32::NAN,
        2 => qkv[3 * 10240 + 9000] = 3.0e38,
        _ => {}
    }
    (hist, qkv, w)
}

/// The Original's tiled convolution of `qkv` through the history `hist` with weights `w` into `out`.
fn conv_old_launch(
    (hist_d, qkv_d, w_d, out): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
) -> OldLaunch {
    let args = vec![
        ffi::KernelArg::Pointer(hd(hist_d)),
        ffi::KernelArg::Pointer(hd(qkv_d)),
        ffi::KernelArg::Pointer(hd(w_d)),
        ffi::KernelArg::Pointer(hd(out)),
        ffi::KernelArg::I64(T as i64),
    ];
    (Kernel::ConvTiled, [80, T.div_ceil(64) as u32, 1], [128, 1, 1], args)
}

/// The staged convolution with its QKV and conv guards writing two status words.
fn conv_new_launch(
    (hist_d, qkv_d, w_d, out): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    status: &DeviceBuffer<'_>,
) -> (usize, u32, Vec<A>) {
    let args = vec![
        A::Address(hd(hist_d)),
        A::Address(hd(qkv_d)),
        A::Address(hd(w_d)),
        A::Address(hd(out)),
        A::I64(T as i64),
        A::Address(status_word(status, 0)),
        A::Address(status_word(status, 1)),
    ];
    (crate::prefill_stage::GDN_CONV_TILED, 40 * T.div_ceil(64) as u32, args)
}

/// The convolution (with its QKV and conv guards) of the staged kernel equals the Original's.
fn conv_stage<'c>(rig: &Rig<'c>, rng: &mut Rng, case: usize) -> ConvOut<'c> {
    let (context, t) = (rig.context, T);
    let (hist, qkv, w) = conv_inputs(rng, case);
    let (hist_d, qkv_d, w_d) = (upload(context, &hist), upload(context, &f32_bytes(&qkv)), upload(context, &w));
    let zero = vec![0u8; t * 10240 * 4];
    let (h_old, h_new) = (upload(context, &zero), upload(context, &zero));
    let status_old = upload(context, &[0u8; 64]);
    let status_new = upload(context, &[0u8; 64]);
    rig.old.run(vec![
        conv_old_launch((&hist_d, &qkv_d, &w_d, &h_old)),
        scan_launch(&qkv_d, &status_old, t * 10240, 0),
        scan_launch(&h_old, &status_old, t * 10240, 1),
    ]);
    let launch = conv_new_launch((&hist_d, &qkv_d, &w_d, &h_new), &status_new);
    run_stage(context, rig.stream, &rig.stage, vec![launch]);
    assert_eq!(download(&h_old, t * 10240 * 4), download(&h_new, t * 10240 * 4), "case {case}: conv output");
    assert_eq!(words(&status_old, 2), words(&status_new, 2), "case {case}: conv status words (qkv, conv)");
    ConvOut { h_old, h_new, status_new }
}

/// L2 over the first 4096 channels of every row, in place; returns the staged kernel's status.
fn l2_stage<'c>(rig: &Rig<'c>, case: usize, conv: &ConvOut<'c>) -> DeviceBuffer<'c> {
    let (context, t) = (rig.context, T);
    let status_l2_old = upload(context, &[0u8; 64]);
    let status_l2_new = upload(context, &[0u8; 64]);
    let l2 = (
        Kernel::L2,
        [32, t as u32, 1],
        [128, 1, 1],
        vec![ffi::KernelArg::Pointer(hd(&conv.h_old)), ffi::KernelArg::F32(EPS)],
    );
    let scan = (
        Kernel::FiniteF32,
        linear(t * 10240).unwrap().0,
        [256, 1, 1],
        vec![
            ffi::KernelArg::Pointer(hd(&conv.h_old)),
            ffi::KernelArg::Pointer(hd(&status_l2_old)),
            ffi::KernelArg::U32((t * 10240) as u32),
        ],
    );
    rig.old.run(vec![l2, scan]);
    let args = vec![A::Address(hd(&conv.h_new)), A::F32(EPS), A::I64(t as i64), A::Address(hd(&status_l2_new))];
    run_stage(context, rig.stream, &rig.stage, vec![(crate::prefill_stage::GDN_L2, (32 * t).div_ceil(2) as u32, args)]);
    assert_eq!(download(&conv.h_old, t * 10240 * 4), download(&conv.h_new, t * 10240 * 4), "case {case}: L2 output");
    // the original scans the whole row (including the V channels the convolution guard already covers)
    assert_eq!(words(&status_l2_old, 1), words(&status_l2_new, 1), "case {case}: L2 status");
    status_l2_new
}

/// What the no-store variant is compared against: the gate, gamma, the Original's FP16 output and statuses.
struct NormOut<'c> {
    z_d: DeviceBuffer<'c>,
    g_d: DeviceBuffer<'c>,
    yh_old: DeviceBuffer<'c>,
    so: DeviceBuffer<'c>,
    sn: DeviceBuffer<'c>,
    oc: Vec<f32>,
}

/// The Original's output-norm chain: the input scan, the norm, the y/y16/gate scans.
fn out_norm_old_launches(
    (z_d, g_d, y_old, yh_old): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    so: &DeviceBuffer<'_>,
) -> Vec<OldLaunch> {
    let t = T;
    let finite = |kernel: Kernel, data: &DeviceBuffer<'_>, slot: usize| -> OldLaunch {
        let args = vec![
            ffi::KernelArg::Pointer(hd(data)),
            ffi::KernelArg::Pointer(status_word(so, slot)),
            ffi::KernelArg::U32((t * 6144) as u32),
        ];
        (kernel, linear(t * 6144).unwrap().0, [256, 1, 1], args)
    };
    let norm_args = vec![
        ffi::KernelArg::Pointer(hd(z_d)),
        ffi::KernelArg::Pointer(hd(g_d)),
        ffi::KernelArg::F32(EPS),
        ffi::KernelArg::Pointer(hd(y_old)),
        ffi::KernelArg::Pointer(hd(yh_old)),
    ];
    vec![
        finite(Kernel::FiniteF32, y_old, 1),
        (Kernel::OutNorm, [t as u32, 48, 1], [128, 1, 1], norm_args),
        finite(Kernel::FiniteF32, y_old, 2),
        finite(Kernel::FiniteF16, yh_old, 3),
        finite(Kernel::FiniteF32, z_d, 0),
    ]
}

/// The staged output-norm launch (`entry`: with or without the dead FP32 store) writing `y`, `yh` and four statuses.
fn out_norm_new_launch(
    entry: usize,
    (z_d, g_d, y, yh): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    status: &DeviceBuffer<'_>,
) -> (usize, u32, Vec<A>) {
    let t = T;
    let args = vec![
        A::Address(hd(z_d)),
        A::Address(hd(g_d)),
        A::F32(EPS),
        A::Address(hd(y)),
        A::Address(hd(yh)),
        A::I64(t as i64),
        A::Address(status_word(status, 0)),
        A::Address(status_word(status, 1)),
        A::Address(status_word(status, 2)),
        A::Address(status_word(status, 3)),
    ];
    (entry, (48 * T).div_ceil(2) as u32, args)
}

/// The output norm of the staged kernel equals the Original's (y, y16, statuses).
fn out_norm_stage<'c>(rig: &Rig<'c>, rng: &mut Rng, case: usize) -> NormOut<'c> {
    let (context, t) = (rig.context, T);
    let z: Vec<f32> = (0..t * 6144).map(|_| rng.f(4.0)).collect();
    let mut oc: Vec<f32> = (0..t * 6144).map(|_| rng.f(2.0)).collect();
    let gamma: Vec<f32> = (0..128).map(|_| rng.f(1.5)).collect();
    match case {
        1 => oc[10 * 6144 + 5] = f32::INFINITY,
        2 => oc[199 * 6144 + 6143] = 3.0e38,
        _ => {}
    }
    let (z_d, g_d) = (upload(context, &f32_bytes(&z)), upload(context, &f32_bytes(&gamma)));
    let (y_old, y_new) = (upload(context, &f32_bytes(&oc)), upload(context, &f32_bytes(&oc)));
    let (yh_old, yh_new) = (upload(context, &vec![0u8; t * 6144 * 2]), upload(context, &vec![0u8; t * 6144 * 2]));
    let (so, sn) = (upload(context, &[0u8; 64]), upload(context, &[0u8; 64]));
    rig.old.run(out_norm_old_launches((&z_d, &g_d, &y_old, &yh_old), &so));
    let launch = out_norm_new_launch(crate::prefill_stage::GDN_OUT_NORM, (&z_d, &g_d, &y_new, &yh_new), &sn);
    run_stage(context, rig.stream, &rig.stage, vec![launch]);
    assert_eq!(download(&y_old, t * 6144 * 4), download(&y_new, t * 6144 * 4), "case {case}: y");
    assert_eq!(download(&yh_old, t * 6144 * 2), download(&yh_new, t * 6144 * 2), "case {case}: y16");
    assert_eq!(words(&so, 4), words(&sn, 4), "case {case}: out-norm status words (z, readout, y, y16)");
    NormOut { z_d, g_d, yh_old, so, sn, oc }
}

/// Row 2.4: the variant without the dead FP32 store writes the same y16 and status words and leaves y holding the
/// readout.
fn no_store_stage(rig: &Rig<'_>, case: usize, norm: &NormOut<'_>) {
    let (context, t) = (rig.context, T);
    let (y_ns, yh_ns, sns) =
        (upload(context, &f32_bytes(&norm.oc)), upload(context, &vec![0u8; t * 6144 * 2]), upload(context, &[0u8; 64]));
    let launch =
        out_norm_new_launch(crate::prefill_stage::GDN_OUT_NORM_Y16, (&norm.z_d, &norm.g_d, &y_ns, &yh_ns), &sns);
    run_stage(context, rig.stream, &rig.stage, vec![launch]);
    assert_eq!(
        download(&norm.yh_old, t * 6144 * 2),
        download(&yh_ns, t * 6144 * 2),
        "case {case}: y16 of the no-store variant"
    );
    assert_eq!(words(&norm.so, 4), words(&sns, 4), "case {case}: status words of the no-store variant");
    assert_eq!(
        download(&y_ns, t * 6144 * 4),
        f32_bytes(&norm.oc),
        "case {case}: the no-store variant leaves y untouched"
    );
}

/// One case of the convolution, L2 and output-norm chain, then the no-store variant.
fn stage_case(rig: &Rig<'_>, rng: &mut Rng, case: usize) {
    let conv = conv_stage(rig, rng, case);
    let status_l2_new = l2_stage(rig, case, &conv);
    let norm = out_norm_stage(rig, rng, case);
    no_store_stage(rig, case, &norm);
    eprintln!(
        "PREFILL-GDN case {case}: conv/L2/out-norm equal; statuses conv {:?} l2 {:?} norm {:?}",
        words(&conv.status_new, 2),
        words(&status_l2_new, 1),
        words(&norm.sn, 4)
    );
}
