//! Deterministic encoded expert-matrix fixtures and the reference MLP of the retained Gate/Up proof (GPU tests only).
//! Builds quantized blocks for each matrix kind with bounded values, runs the same Down kernel and a download and re-
//! upload reference chain, and checks the outputs are bit-exact and the uploaded matrices unchanged.

use super::{
    Cell, Context, DenseFormat, DeviceBuffer, DriverError, FF, MatrixDims, MoeMatrixKind, N, ProjectionKind,
    ProjectionSpec, Result, RoutedFormat, download_f32, driver_error, finish_cached_mlp, launch_projection,
    project_retained_gate_up, upload_bytes, upload_f32,
};

// Elements per block and bytes per block of a fixture format.
fn block_geometry(kind: MoeMatrixKind) -> (usize, usize) {
    use MoeMatrixKind as K;
    match kind {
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
    }
}

// One deterministic block with a literal F16 scale (and minimum) in its header.
fn fill_block(kind: MoeMatrixKind, (row, block, variant): (usize, usize, usize), chunk: &mut [u8]) {
    use MoeMatrixKind as K;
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

pub(super) fn encoded(kind: MoeMatrixKind, rows: usize, columns: usize, variant: usize) -> Vec<u8> {
    let (elements, bytes) = block_geometry(kind);
    let stride = columns / elements * bytes;
    let mut values = vec![0; rows * stride];
    for (row, chunk) in values.chunks_exact_mut(stride).enumerate() {
        for (block, chunk) in chunk.chunks_exact_mut(bytes).enumerate() {
            fill_block(kind, (row, block, variant), chunk);
        }
    }
    values
}

pub(super) fn exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (i, (left, right)) in left.iter().zip(right).enumerate() {
        assert!(left.is_finite() && right.is_finite());
        assert_eq!(left.to_bits(), right.to_bits(), "word{i}");
    }
}

pub(super) fn bounded_gate_up(kind: MoeMatrixKind, variant: usize) -> Vec<u8> {
    let mut values = encoded(kind, FF, N, variant);
    if matches!(kind, MoeMatrixKind::RoutedIq4Nl | MoeMatrixKind::Q8_0) {
        panic!("bounded fixture admits only Gate/Up formats");
    }
    let (_, block_bytes) = block_geometry(kind);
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

pub(super) fn down_projection(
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
    context.project_q8_1(matrix, hidden, output, ProjectionSpec { kind: projection, rows: N, columns: FF })
}

pub(super) fn raw<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> DeviceBuffer<'ctx> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(context, &bytes).unwrap()
}

pub(super) fn down(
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

// Genuine retained reference chain: completed finite readback, two uploads, original SwiGLU and same actual Down
// kernel. No host numerical oracle. Returns the expected hidden activations and Down output.
fn reference_mlp(
    context: &Context<'_>,
    (gate, up): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    down_kind: MoeMatrixKind,
    down_matrix: &DeviceBuffer<'_>,
) -> (Box<[f32]>, Box<[f32]>) {
    let gate_values = download_f32(gate, FF).unwrap();
    let up_values = download_f32(up, FF).unwrap();
    let old_gate = upload_f32(context, &gate_values).unwrap();
    let old_up = upload_f32(context, &up_values).unwrap();
    let mut old_hidden = context.allocate(FF * 4).unwrap();
    context.moe_swiglu_f32(&old_gate, &old_up, &mut old_hidden).unwrap();
    let expected_hidden = download_f32(&old_hidden, FF).unwrap();
    for value in expected_hidden.iter() {
        assert!(value.abs() <= 400., "fixture exceeds predeclared Q8 header domain");
    }
    let expected = down(context, down_kind, down_matrix, &old_hidden).unwrap();
    old_hidden.release().unwrap();
    old_up.release().unwrap();
    old_gate.release().unwrap();
    (expected_hidden, expected)
}

pub(super) fn compare_mlp(
    context: &Context<'_>,
    gate: DeviceBuffer<'_>,
    up: DeviceBuffer<'_>,
    down_kind: MoeMatrixKind,
    down_matrix: &DeviceBuffer<'_>,
) {
    let (expected_hidden, expected) = reference_mlp(context, (&gate, &up), down_kind, down_matrix);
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

fn assert_matrices_unchanged(matrices: [(&DeviceBuffer<'_>, &Vec<u8>); 3]) {
    for (matrix, bytes) in matrices {
        let mut unchanged = vec![0; bytes.len()];
        matrix.copy_to(&mut unchanged).unwrap();
        assert_eq!(&unchanged, bytes);
    }
}

fn format_input(zero: bool) -> Vec<f32> {
    (0..N).map(|i| if zero { if i % 2 == 0 { -0.0 } else { 0.0 } } else { ((i % 31) as f32 - 15.) / 2048. }).collect()
}

pub(super) fn format_case(context: &Context<'_>, kind: MoeMatrixKind, routed: bool, zero: bool) {
    let input = format_input(zero);
    let gate_bytes = bounded_gate_up(kind, 0);
    let up_bytes = bounded_gate_up(kind, 1);
    let down_kind = if routed { MoeMatrixKind::RoutedIq4Nl } else { MoeMatrixKind::Q8_0 };
    let down_bytes = encoded(down_kind, N, FF, 2);
    let x = upload_f32(context, &input).unwrap();
    let gate_matrix = upload_bytes(context, &gate_bytes).unwrap();
    let up_matrix = upload_bytes(context, &up_bytes).unwrap();
    let down_matrix = upload_bytes(context, &down_bytes).unwrap();
    let dims = MatrixDims { kind, rows: FF, columns: N };
    let gate =
        project_retained_gate_up(context, |out| launch_projection(context, dims, &gate_matrix, &x, out)).unwrap();
    let up = project_retained_gate_up(context, |out| launch_projection(context, dims, &up_matrix, &x, out)).unwrap();
    for buffer in [&gate, &up] {
        for value in download_f32(buffer, FF).unwrap().iter() {
            assert!(value.abs() < 20., "fixture exceeds predeclared Gate/Up bound");
        }
    }
    compare_mlp(context, gate, up, down_kind, &down_matrix);
    exact(&download_f32(&x, N).unwrap(), &input);
    assert_matrices_unchanged([(&gate_matrix, &gate_bytes), (&up_matrix, &up_bytes), (&down_matrix, &down_bytes)]);
    down_matrix.release().unwrap();
    up_matrix.release().unwrap();
    gate_matrix.release().unwrap();
    x.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    println!("MOE_RETAINED PASS {kind:?} zero={zero} hidden640_down2560_bits=3200");
}
