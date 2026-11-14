//! Refusal cases of the retained Gate/Up proof: the fixture of a former domain failure, non-finite hidden values, a
//! late NaN written by a real projection, a Down shape mismatch, and saturation. Each case must be refused by genuine
//! native admission before the retained projection owner is published.

use super::{
    Cell, Context, DeviceBuffer, DriverError, Error, FF, MatrixDims, MoeMatrixKind, N, compare_mlp, down_projection,
    download_f32, encoded, finish_cached_mlp, launch_projection, project_retained_gate_up, raw, upload_bytes,
    upload_f32,
};

struct DomainFixture<'ctx> {
    x: DeviceBuffer<'ctx>,
    gate_matrix: DeviceBuffer<'ctx>,
    up_matrix: DeviceBuffer<'ctx>,
    down_matrix: DeviceBuffer<'ctx>,
    gate: DeviceBuffer<'ctx>,
    up: DeviceBuffer<'ctx>,
    hidden: DeviceBuffer<'ctx>,
}

impl<'ctx> DomainFixture<'ctx> {
    fn build(context: &'ctx Context<'_>) -> Self {
        let input: Vec<f32> = (0..N).map(|i| ((i % 31) as f32 - 15.) / 8.).collect();
        let x = upload_f32(context, &input).unwrap();
        let gate_matrix = upload_bytes(context, &encoded(MoeMatrixKind::Iq3Xxs, FF, N, 0)).unwrap();
        let up_matrix = upload_bytes(context, &encoded(MoeMatrixKind::Iq3Xxs, FF, N, 1)).unwrap();
        let down_matrix = upload_bytes(context, &encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 2)).unwrap();
        let gate = project_retained_gate_up(context, |output| {
            launch_projection(
                context,
                MatrixDims { kind: MoeMatrixKind::Iq3Xxs, rows: FF, columns: N },
                &gate_matrix,
                &x,
                output,
            )
        })
        .unwrap();
        let up = project_retained_gate_up(context, |output| {
            launch_projection(
                context,
                MatrixDims { kind: MoeMatrixKind::Iq3Xxs, rows: FF, columns: N },
                &up_matrix,
                &x,
                output,
            )
        })
        .unwrap();
        let mut hidden = context.allocate(FF * 4).unwrap();
        context.moe_swiglu_f32(&gate, &up, &mut hidden).unwrap();
        Self { x, gate_matrix, up_matrix, down_matrix, gate, up, hidden }
    }

    fn release(self) {
        self.hidden.release().unwrap();
        self.up.release().unwrap();
        self.gate.release().unwrap();
        self.down_matrix.release().unwrap();
        self.up_matrix.release().unwrap();
        self.gate_matrix.release().unwrap();
        self.x.release().unwrap();
    }
}

fn hidden_extrema(values: &[f32]) -> (f32, f64) {
    let maximum = values.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
    let maximum_sum = values
        .as_chunks::<32>()
        .0
        .iter()
        .map(|warp| warp.iter().map(|value| f64::from(*value)).sum::<f64>().abs())
        .fold(0.0f64, f64::max);
    (maximum, maximum_sum)
}

pub(super) fn former_fixture_domain_refusal(context: &Context<'_>) {
    // One new diagnostic of the actual prior failure, in the same scheduled
    // run: original scale1/input/8 chain, preserving the raw driver error.
    let fixture = DomainFixture::build(context);
    let values = download_f32(&fixture.hidden, FF).unwrap();
    let (maximum, maximum_sum) = hidden_extrema(&values);
    let mut output = context.allocate(N * 4).unwrap();
    let sentinel = vec![0xa5; N * 4];
    output.copy_from(&sentinel).unwrap();
    let charged = context.allocated_bytes();
    let result =
        down_projection(context, MoeMatrixKind::RoutedIq4Nl, &fixture.down_matrix, &fixture.hidden, &mut output);
    println!(
        "MOE_RETAINED original_domain raw_down_error={result:?} hidden_abs_max={maximum} warp_sum_abs_max={maximum_sum}"
    );
    assert_eq!(result, Err(DriverError::InvalidQ8Activation));
    assert_eq!(context.allocated_bytes(), charged);
    let mut untouched = vec![0; sentinel.len()];
    output.copy_to(&mut untouched).unwrap();
    assert_eq!(untouched, sentinel);
    output.release().unwrap();
    fixture.release();
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
}

fn nonfinite_hidden_refused(context: &Context<'_>) {
    for (gate_bad, bits) in [(true, 0x7fc00001u32), (false, 0x7f800000)] {
        let mut gate_values = vec![0.25; FF];
        let mut up_values = vec![0.5; FF];
        if gate_bad {
            gate_values[FF - 1] = f32::from_bits(bits);
        } else {
            up_values[FF - 1] = f32::from_bits(bits);
        }
        let called = Cell::new(false);
        let result = finish_cached_mlp(context, raw(context, &gate_values), raw(context, &up_values), |_| {
            called.set(true);
            panic!("nonfinite hidden must not enter Down");
        });
        assert_eq!(result.err(), Some(Error::NonFinite));
        assert!(!called.get());
        assert_eq!(context.allocated_bytes(), 0);
    }
}

fn late_nan_projection_refused(context: &Context<'_>) {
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
            MatrixDims { kind: MoeMatrixKind::Q6K, rows: FF, columns: N },
            &w,
            &x,
            out
        ))
        .err(),
        Some(Error::NonFinite)
    );
    assert_eq!(context.allocated_bytes(), initial);
    x.release().unwrap();
    w.release().unwrap();
}

fn down_shape_refused(context: &Context<'_>) {
    // Down shape refusal is genuine native admission, not a fabricated error.
    let w = upload_bytes(context, &encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 0)).unwrap();
    let mut wrong = context.allocate(N * 4 - 4).unwrap();
    let sentinel = vec![0xa5; N * 4 - 4];
    wrong.copy_from(&sentinel).unwrap();
    let initial = context.allocated_bytes();
    let result = finish_cached_mlp(context, raw(context, &[0.25; FF]), raw(context, &[0.5; FF]), |hidden| {
        launch_projection(
            context,
            MatrixDims { kind: MoeMatrixKind::RoutedIq4Nl, rows: N, columns: FF },
            &w,
            hidden,
            &mut wrong,
        )?;
        panic!("wrong Down output must refuse");
    });
    assert_eq!(result.err(), Some(Error::InvalidDimension));
    assert_eq!(context.allocated_bytes(), initial);
    let mut unchanged = vec![0; sentinel.len()];
    wrong.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, sentinel);
    wrong.release().unwrap();
    w.release().unwrap();
}

pub(super) fn saturation_and_refusals(context: &Context<'_>) {
    let down_bytes = encoded(MoeMatrixKind::RoutedIq4Nl, N, FF, 3);
    let matrix = upload_bytes(context, &down_bytes).unwrap();
    let gate = upload_f32(context, &[-1000.; FF]).unwrap();
    let up = upload_f32(context, &[1.; FF]).unwrap();
    compare_mlp(context, gate, up, MoeMatrixKind::RoutedIq4Nl, &matrix);
    matrix.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    nonfinite_hidden_refused(context);
    late_nan_projection_refused(context);
    down_shape_refused(context);
    assert_eq!(context.allocated_bytes(), 0);
}
