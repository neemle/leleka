//! New retained Gate/Up lifecycle proof through actual projection/SwiGLU/Down.
#![cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::*;
use leleka_cuda_driver::Driver;
use std::cell::Cell;

fn encoded(kind: MoeMatrixKind, rows: usize, columns: usize, variant: usize) -> Vec<u8> {
    use MoeMatrixKind as K;
    let (elements, bytes) = match kind {
        K::Iq3Xxs => (256, 98),
        K::Iq3S => (256, 110),
        K::Iq2S => (256, 82),
        K::RoutedIq4Xs | K::DenseIq4Xs => (256, 136),
        K::Q4K => (256, 144),
        K::Q5K => (256, 176),
        K::Q6K => (256, 210),
        K::RoutedIq4Nl => (32, 18),
        K::Q8_0 => (32, 34),
        _ => panic!("fixture has no other format"),
    };
    let stride = columns / elements * bytes;
    let mut values = vec![0; rows * stride];
    for (row, chunk) in values.chunks_exact_mut(stride).enumerate() {
        for (block, chunk) in chunk.chunks_exact_mut(bytes).enumerate() {
            for (i, byte) in chunk.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + i * 37 + 11 + variant * 53) % 256) as u8;
            }
            if kind == K::Q6K {
                chunk[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
            } else {
                chunk[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                if matches!(kind, K::Q4K | K::Q5K) {
                    chunk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                }
            }
        }
    }
    values
}

fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (i, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{i}");
    }
}

fn bounded_gate_up(kind: MoeMatrixKind, variant: usize) -> Vec<u8> {
    let mut values = encoded(kind, FF, N, variant);
    let block_bytes = match kind {
        MoeMatrixKind::Iq3Xxs => 98,
        MoeMatrixKind::Iq3S => 110,
        MoeMatrixKind::Iq2S => 82,
        MoeMatrixKind::RoutedIq4Xs | MoeMatrixKind::DenseIq4Xs => 136,
        MoeMatrixKind::Q4K => 144,
        MoeMatrixKind::Q5K => 176,
        MoeMatrixKind::Q6K => 210,
        _ => panic!("bounded fixture admits only Gate/Up formats"),
    };
    for block in values.chunks_exact_mut(block_bytes) {
        let scale_offset = if kind == MoeMatrixKind::Q6K { 208 } else { 0 };
        // Literal F16 2^-12; affine minima use 2^-13. Packed patterns stay
        // unchanged. Together with |input|<=15/2048, source packed bounds
        // conservatively give |Gate/Up|<20, |hidden|<=400, warp|sum|<=12800.
        block[scale_offset..scale_offset + 2].copy_from_slice(&0x0c00u16.to_le_bytes());
        if matches!(kind, MoeMatrixKind::Q4K | MoeMatrixKind::Q5K) {
            block[2..4].copy_from_slice(&0x0800u16.to_le_bytes());
        }
    }
    values
}

fn down_projection(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: &DeviceBuffer<'_>,
    hidden: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
) -> std::result::Result<(), DriverError> {
    let projection = match kind {
        MoeMatrixKind::RoutedIq4Nl => ProjectionKind::Routed(RoutedFormat::IQ4_NL),
        MoeMatrixKind::Q8_0 => ProjectionKind::Dense(DenseFormat::Q8_0),
        _ => panic!("fixture admits only the original two Down formats"),
    };
    context.project_q8_1(
        matrix,
        hidden,
        output,
        ProjectionSpec {
            kind: projection,
            rows: N,
            columns: FF,
        },
    )
}

fn raw<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> DeviceBuffer<'ctx> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(context, &bytes).unwrap()
}

fn down(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: &DeviceBuffer<'_>,
    hidden: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let mut output = context.allocate(N * 4).map_err(driver_error)?;
    let result = down_projection(context, kind, matrix, hidden, &mut output)
        .inspect_err(|error| eprintln!("MOE_RETAINED raw_down_error={error:?}"))
        .map_err(driver_error)
        .and_then(|()| download_f32(&output, N));
    let closed = output.release().map_err(driver_error);
    let values = result?;
    closed?;
    Ok(values)
}

fn compare_mlp(
    context: &Context<'_>,
    gate: DeviceBuffer<'_>,
    up: DeviceBuffer<'_>,
    down_kind: MoeMatrixKind,
    down_matrix: &DeviceBuffer<'_>,
) {
    // Genuine retained reference chain: completed finite readback, two uploads,
    // original SwiGLU and same actual Down kernel. No host numerical oracle.
    let gate_values = download_f32(&gate, FF).unwrap();
    let up_values = download_f32(&up, FF).unwrap();
    let old_gate = upload_f32(context, &gate_values).unwrap();
    let old_up = upload_f32(context, &up_values).unwrap();
    let mut old_hidden = context.allocate(FF * 4).unwrap();
    context
        .moe_swiglu_f32(&old_gate, &old_up, &mut old_hidden)
        .unwrap();
    let expected_hidden = download_f32(&old_hidden, FF).unwrap();
    for value in expected_hidden.iter() {
        assert!(
            value.abs() <= 400.,
            "fixture exceeds predeclared Q8 header domain"
        );
    }
    let expected = down(context, down_kind, down_matrix, &old_hidden).unwrap();
    old_hidden.release().unwrap();
    old_up.release().unwrap();
    old_gate.release().unwrap();
    let retained = context.allocated_bytes();
    let called = Cell::new(false);
    let actual = finish_cached_mlp(context, gate, up, |hidden| {
        called.set(true);
        exact(&download_f32(hidden, FF)?, &expected_hidden);
        down(context, down_kind, down_matrix, hidden)
    })
    .unwrap();
    assert!(called.get());
    exact(&actual, &expected);
    assert_eq!(context.allocated_bytes(), retained - 2 * FF * 4);
}

fn format_case(context: &Context<'_>, kind: MoeMatrixKind, routed: bool, zero: bool) {
    let input: Vec<f32> = (0..N)
        .map(|i| {
            if zero {
                if i % 2 == 0 { -0.0 } else { 0.0 }
            } else {
                ((i % 31) as f32 - 15.) / 2048.
            }
        })
        .collect();
    let gate_bytes = bounded_gate_up(kind, 0);
    let up_bytes = bounded_gate_up(kind, 1);
    let down_kind = if routed {
        MoeMatrixKind::RoutedIq4Nl
    } else {
        MoeMatrixKind::Q8_0
    };
    let down_bytes = encoded(down_kind, N, FF, 2);
    let x = upload_f32(context, &input).unwrap();
    let gate_matrix = upload_bytes(context, &gate_bytes).unwrap();
    let up_matrix = upload_bytes(context, &up_bytes).unwrap();
    let down_matrix = upload_bytes(context, &down_bytes).unwrap();
    let gate = project_retained_gate_up(context, |out| {
        launch_projection(context, kind, &gate_matrix, &x, out, FF, N)
    })
    .unwrap();
    let up = project_retained_gate_up(context, |out| {
        launch_projection(context, kind, &up_matrix, &x, out, FF, N)
    })
    .unwrap();
    for buffer in [&gate, &up] {
        for value in download_f32(buffer, FF).unwrap().iter() {
            assert!(
                value.abs() < 20.,
                "fixture exceeds predeclared Gate/Up bound"
            );
        }
    }
    compare_mlp(context, gate, up, down_kind, &down_matrix);
    exact(&download_f32(&x, N).unwrap(), &input);
    for (matrix, bytes) in [
        (&gate_matrix, &gate_bytes),
        (&up_matrix, &up_bytes),
        (&down_matrix, &down_bytes),
    ] {
        let mut unchanged = vec![0; bytes.len()];
        matrix.copy_to(&mut unchanged).unwrap();
        assert_eq!(&unchanged, bytes);
    }
    down_matrix.release().unwrap();
    up_matrix.release().unwrap();
    gate_matrix.release().unwrap();
    x.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    println!("MOE_RETAINED PASS {kind:?} zero={zero} hidden640_down2560_bits=3200");
}

fn former_fixture_domain_refusal(context: &Context<'_>) {
    // One new diagnostic of the actual prior failure, in the same scheduled
    // run: original scale1/input/8 chain, preserving the raw driver error.
    let input: Vec<f32> = (0..N).map(|i| ((i % 31) as f32 - 15.) / 8.).collect();
    let x = upload_f32(context, &input).unwrap();
    let gate_matrix = upload_bytes(context, &encoded(MoeMatrixKind::Iq3Xxs, FF, N, 0)).unwrap();
    let up_matrix = upload_bytes(context, &encoded(MoeMatrixKind::Iq3Xxs, FF, N, 1)).unwrap();
    let down_matrix =
        upload_bytes(context, &encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 2)).unwrap();
    let gate = project_retained_gate_up(context, |output| {
        launch_projection(
            context,
            MoeMatrixKind::Iq3Xxs,
            &gate_matrix,
            &x,
            output,
            FF,
            N,
        )
    })
    .unwrap();
    let up = project_retained_gate_up(context, |output| {
        launch_projection(
            context,
            MoeMatrixKind::Iq3Xxs,
            &up_matrix,
            &x,
            output,
            FF,
            N,
        )
    })
    .unwrap();
    let mut hidden = context.allocate(FF * 4).unwrap();
    context.moe_swiglu_f32(&gate, &up, &mut hidden).unwrap();
    let values = download_f32(&hidden, FF).unwrap();
    let maximum = values
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let maximum_sum = values
        .as_chunks::<32>()
        .0
        .iter()
        .map(|warp| {
            warp.iter()
                .map(|value| f64::from(*value))
                .sum::<f64>()
                .abs()
        })
        .fold(0.0f64, f64::max);
    let mut output = context.allocate(N * 4).unwrap();
    let sentinel = vec![0xa5; N * 4];
    output.copy_from(&sentinel).unwrap();
    let charged = context.allocated_bytes();
    let result = down_projection(
        context,
        MoeMatrixKind::RoutedIq4Nl,
        &down_matrix,
        &hidden,
        &mut output,
    );
    println!(
        "MOE_RETAINED original_domain raw_down_error={result:?} hidden_abs_max={maximum} warp_sum_abs_max={maximum_sum}"
    );
    assert_eq!(result, Err(DriverError::InvalidQ8Activation));
    assert_eq!(context.allocated_bytes(), charged);
    let mut untouched = vec![0; sentinel.len()];
    output.copy_to(&mut untouched).unwrap();
    assert_eq!(untouched, sentinel);
    output.release().unwrap();
    hidden.release().unwrap();
    up.release().unwrap();
    gate.release().unwrap();
    down_matrix.release().unwrap();
    up_matrix.release().unwrap();
    gate_matrix.release().unwrap();
    x.release().unwrap();
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
}

fn saturation_and_refusals(context: &Context<'_>) {
    let down_bytes = encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 3);
    let matrix = upload_bytes(context, &down_bytes).unwrap();
    let gate = upload_f32(context, &[-1000.; FF]).unwrap();
    let up = upload_f32(context, &[1.; FF]).unwrap();
    compare_mlp(context, gate, up, MoeMatrixKind::RoutedIq4Nl, &matrix);
    matrix.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    for (gate_bad, bits) in [(true, 0x7fc00001u32), (false, 0x7f800000)] {
        let mut gate_values = vec![0.25; FF];
        let mut up_values = vec![0.5; FF];
        if gate_bad {
            gate_values[FF - 1] = f32::from_bits(bits);
        } else {
            up_values[FF - 1] = f32::from_bits(bits);
        }
        let called = Cell::new(false);
        let result = finish_cached_mlp(
            context,
            raw(context, &gate_values),
            raw(context, &up_values),
            |_| {
                called.set(true);
                panic!("nonfinite hidden must not enter Down");
            },
        );
        assert_eq!(result.err(), Some(Error::NonFinite));
        assert!(!called.get());
        assert_eq!(context.allocated_bytes(), 0);
    }
    // Actual projection writes a late NaN, exercising finite admission before
    // the newly retained projection owner can be published.
    let mut malformed = encoded(MoeMatrixKind::Q6K, FF, N, 0);
    let end = malformed.len();
    malformed[end - 2..].copy_from_slice(&0x7e01u16.to_le_bytes());
    let w = upload_bytes(context, &malformed).unwrap();
    let x = upload_f32(context, &[0.25; N]).unwrap();
    let initial = context.allocated_bytes();
    assert_eq!(
        project_retained_gate_up(context, |out| launch_projection(
            context,
            MoeMatrixKind::Q6K,
            &w,
            &x,
            out,
            FF,
            N
        ))
        .err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), initial);
    x.release().unwrap();
    w.release().unwrap();
    // Down shape refusal is genuine native admission, not a fabricated error.
    let w = upload_bytes(context, &encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 0)).unwrap();
    let mut wrong = context.allocate(N * 4 - 4).unwrap();
    let sentinel = vec![0xa5; N * 4 - 4];
    wrong.copy_from(&sentinel).unwrap();
    let initial = context.allocated_bytes();
    let result = finish_cached_mlp(
        context,
        raw(context, &[0.25; FF]),
        raw(context, &[0.5; FF]),
        |hidden| {
            launch_projection(
                context,
                MoeMatrixKind::RoutedIq4Nl,
                &w,
                hidden,
                &mut wrong,
                N,
                FF,
            )?;
            panic!("wrong Down output must refuse");
        },
    );
    assert_eq!(result.err(), Some(Error::InvalidDimension));
    assert_eq!(context.allocated_bytes(), initial);
    let mut unchanged = vec![0; sentinel.len()];
    wrong.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, sentinel);
    wrong.release().unwrap();
    w.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
}

#[test]
#[ignore = "root schedules one changed retained-MoE component proof"]
fn retained_gate_up_matches_legacy_chain_and_closes_failed_candidates() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    former_fixture_domain_refusal(&context);
    for (kind, routed) in [
        (MoeMatrixKind::Iq3Xxs, true),
        (MoeMatrixKind::Iq3S, true),
        (MoeMatrixKind::Iq2S, true),
        (MoeMatrixKind::RoutedIq4Xs, true),
        (MoeMatrixKind::Q4K, false),
        (MoeMatrixKind::Q5K, false),
        (MoeMatrixKind::Q6K, false),
        (MoeMatrixKind::DenseIq4Xs, false),
    ] {
        for zero in [false, true] {
            format_case(&context, kind, routed, zero);
        }
    }
    saturation_and_refusals(&context);
    let small = device.create_context(2 * FF * 4).unwrap();
    assert_eq!(
        finish_cached_mlp(
            &small,
            raw(&small, &[0.25; FF]),
            raw(&small, &[0.5; FF]),
            |_| panic!("budget must refuse before Down")
        )
        .err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    let small = device.create_context(FF * 4 - 1).unwrap();
    assert_eq!(
        project_retained_gate_up(&small, |_| panic!("budget must refuse before projection")).err(),
        Some(Error::InputAllocation)
    );
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    println!(
        "MOE_RETAINED COMPLETE paired_words=54400 finite_cases=17 original_refusal_cases=6 domain_diagnostic_refusals=1 allocated=0"
    );
}
