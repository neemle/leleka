//! Changed per-step Q8 ownership against the admitted, unchanged projection path.
//! Exact transport/math equality only; no model-quality or throughput claim.
#![cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use leleka_cuda_driver::{
    Context, DeviceBuffer, Driver, Error, ProjectionKind, ProjectionSpec, RoutedFormat, RoutedGateUpQ8,
};

const ROWS: usize = 640;
const COLUMNS: usize = 2560;
const OUTPUT_BYTES: usize = 2560;
const INPUT_BYTES: usize = 10240;
const PREPARED_BYTES: usize = 2880;

fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> DeviceBuffer<'a> {
    let mut buffer = context.allocate(bytes.len()).unwrap();
    buffer.copy_from(bytes).unwrap();
    buffer
}

fn read(buffer: &DeviceBuffer<'_>, bytes: usize) -> Vec<u8> {
    let mut result = vec![0; bytes];
    buffer.copy_to(&mut result).unwrap();
    result
}

fn activation(zero: bool) -> Vec<u8> {
    (0..COLUMNS)
        .flat_map(|i| {
            let value =
                if zero { if i.is_multiple_of(2) { -0.0f32 } else { 0.0 } } else { ((i % 31) as f32 - 15.) / 8. };
            value.to_le_bytes()
        })
        .collect()
}

// Independent retained fixture convention: ten 256-element blocks per row;
// literal binary16 scale 1. Gate/Up have distinct fixed integer byte patterns.
fn weights(block_bytes: usize, variant: usize) -> Vec<u8> {
    let stride = 10 * block_bytes;
    let mut encoded = vec![0; ROWS * stride];
    for (row, bytes) in encoded.chunks_exact_mut(stride).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = ((row * 17 + block * 29 + i * 37 + 11 + variant * 53) % 256) as u8;
            }
            bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
    encoded
}

fn reference_rows(
    context: &Context<'_>,
    matrices: [&DeviceBuffer<'_>; 2],
    x: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    spec: ProjectionSpec,
) -> Vec<Vec<u8>> {
    let initial = context.allocated_bytes();
    // Reference is obtained first from the old public path, never from the
    // prepared implementation or a host reimplementation of quantization.
    let mut reference = Vec::with_capacity(2);
    for matrix in matrices {
        context.project_q8_1(matrix, x, output, spec).unwrap();
        reference.push(read(output, OUTPUT_BYTES));
        assert_eq!(context.allocated_bytes(), initial);
    }
    reference
}

fn assert_rows_exact(actual: &[u8], expected: &[u8], format: RoutedFormat, zero: bool) {
    assert_eq!(actual.len(), OUTPUT_BYTES);
    let words = actual.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter());
    for (row, (actual, expected)) in words.enumerate() {
        let actual = u32::from_le_bytes(*actual);
        let expected = u32::from_le_bytes(*expected);
        assert!(f32::from_bits(actual).is_finite());
        assert!(f32::from_bits(expected).is_finite());
        assert_eq!(actual, expected, "{format:?} zero={zero} row={row}");
    }
    assert_eq!(&actual[OUTPUT_BYTES - 4..], &expected[OUTPUT_BYTES - 4..]);
}

fn project_prepared(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    prepared: &RoutedGateUpQ8<'_>,
    output: &mut DeviceBuffer<'_>,
    format: RoutedFormat,
) {
    output.copy_from(&[0x5a; OUTPUT_BYTES]).unwrap();
    context.project_routed_gate_up_prepared(matrix, prepared, output, format).unwrap();
}

fn pair(context: &Context<'_>, format: RoutedFormat, block_bytes: usize, zero: bool) {
    let input = activation(zero);
    let gate_bytes = weights(block_bytes, 0);
    let up_bytes = weights(block_bytes, 1);
    let x = upload(context, &input);
    let gate = upload(context, &gate_bytes);
    let up = upload(context, &up_bytes);
    let mut output = upload(context, &[0xa5; OUTPUT_BYTES]);
    let initial = context.allocated_bytes();
    let spec = ProjectionSpec { kind: ProjectionKind::Routed(format), rows: ROWS, columns: COLUMNS };
    let reference = reference_rows(context, [&gate, &up], &x, &mut output, spec);
    let prepared = context.prepare_routed_gate_up_q8(&x).unwrap();
    assert_eq!(context.allocated_bytes(), initial + PREPARED_BYTES);
    for (matrix, expected) in [&gate, &up].into_iter().zip(&reference) {
        project_prepared(context, matrix, &prepared, &mut output, format);
        assert_eq!(context.allocated_bytes(), initial + PREPARED_BYTES);
        assert_rows_exact(&read(&output, OUTPUT_BYTES), expected, format, zero);
    }
    assert_eq!(read(&x, INPUT_BYTES), input);
    assert_eq!(read(&gate, gate_bytes.len()), gate_bytes);
    assert_eq!(read(&up, up_bytes.len()), up_bytes);
    prepared.close().unwrap();
    assert_eq!(context.allocated_bytes(), initial);
    output.release().unwrap();
    up.release().unwrap();
    gate.release().unwrap();
    x.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    println!("PREPARED_Q8 PASS {format:?} zero={zero} projections=2 exact_words=1280");
}

fn refuses_without_output_change<'buffer>(
    context: &Context<'_>,
    output: &mut DeviceBuffer<'buffer>,
    bytes: usize,
    expected: Error,
    operation: impl FnOnce(&mut DeviceBuffer<'buffer>) -> Result<(), Error>,
) {
    let sentinel = vec![0xa5; bytes];
    output.copy_from(&sentinel).unwrap();
    let initial = context.allocated_bytes();
    assert_eq!(operation(output), Err(expected));
    assert_eq!(context.allocated_bytes(), initial);
    assert_eq!(read(output, bytes), sentinel);
}

fn refuse_bad_activation_lengths(context: &Context<'_>) {
    for bytes in [10236, 10244] {
        let source = vec![0; bytes];
        let x = upload(context, &source);
        let initial = context.allocated_bytes();
        assert!(matches!(context.prepare_routed_gate_up_q8(&x), Err(Error::InvalidProjectionShape)));
        assert_eq!(context.allocated_bytes(), initial);
        assert_eq!(read(&x, bytes), source);
        x.release().unwrap();
    }
}

fn refuse_foreign_and_tiny_activation(context: &Context<'_>, foreign: &Context<'_>, tiny: &Context<'_>, input: &[u8]) {
    let foreign_x = upload(foreign, input);
    assert!(matches!(context.prepare_routed_gate_up_q8(&foreign_x), Err(Error::ContextMismatch)));
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), INPUT_BYTES);
    assert_eq!(read(&foreign_x, INPUT_BYTES), input);
    foreign_x.release().unwrap();
    // 10240+2880+4=13124: this context is exactly one byte short.
    let tiny_x = upload(tiny, input);
    assert!(matches!(tiny.prepare_routed_gate_up_q8(&tiny_x), Err(Error::BudgetExceeded)));
    assert_eq!(tiny.allocated_bytes(), INPUT_BYTES);
    assert_eq!(read(&tiny_x, INPUT_BYTES), input);
    tiny_x.release().unwrap();
}

fn refuse_nonfinite_activation(context: &Context<'_>, input: &[u8]) {
    // Nonzero native quantizer status must free both temporary allocations,
    // preserve the final source word and never publish a prepared owner.
    for bits in [0x7fc00001u32, 0x7f800000, 0xff800000] {
        let mut malformed = input.to_vec();
        malformed[INPUT_BYTES - 4..].copy_from_slice(&bits.to_le_bytes());
        let bad = upload(context, &malformed);
        let initial = context.allocated_bytes();
        assert!(matches!(context.prepare_routed_gate_up_q8(&bad), Err(Error::InvalidQ8Activation)));
        assert_eq!(context.allocated_bytes(), initial);
        assert_eq!(read(&bad, INPUT_BYTES), malformed);
        bad.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
}

fn refuse_wrong_sizes(
    context: &Context<'_>,
    out: &mut DeviceBuffer<'_>,
    w: &DeviceBuffer<'_>,
    prepared: &RoutedGateUpQ8<'_>,
) {
    for bytes in [627196, 627204] {
        let wrong = upload(context, &vec![0; bytes]);
        refuses_without_output_change(context, out, OUTPUT_BYTES, Error::InvalidProjectionShape, |out| {
            context.project_routed_gate_up_prepared(&wrong, prepared, out, RoutedFormat::IQ3_XXS)
        });
        wrong.release().unwrap();
    }
    for bytes in [2556, 2564] {
        let mut wrong = upload(context, &vec![0; bytes]);
        refuses_without_output_change(context, &mut wrong, bytes, Error::InvalidProjectionShape, |out| {
            context.project_routed_gate_up_prepared(w, prepared, out, RoutedFormat::IQ3_XXS)
        });
        wrong.release().unwrap();
    }
}

fn refuse_foreign_context(
    context: &Context<'_>,
    foreign: &Context<'_>,
    out: &mut DeviceBuffer<'_>,
    w: &DeviceBuffer<'_>,
    prepared: &RoutedGateUpQ8<'_>,
) {
    refuses_without_output_change(context, out, OUTPUT_BYTES, Error::ContextMismatch, |out| {
        foreign.project_routed_gate_up_prepared(w, prepared, out, RoutedFormat::IQ3_XXS)
    });
}

fn refuse_foreign_weights(
    context: &Context<'_>,
    foreign: &Context<'_>,
    out: &mut DeviceBuffer<'_>,
    encoded: &[u8],
    prepared: &RoutedGateUpQ8<'_>,
) {
    let foreign_w = upload(foreign, encoded);
    refuses_without_output_change(context, out, OUTPUT_BYTES, Error::ContextMismatch, |out| {
        context.project_routed_gate_up_prepared(&foreign_w, prepared, out, RoutedFormat::IQ3_XXS)
    });
    foreign_w.release().unwrap();
}

fn refuse_foreign_output(
    context: &Context<'_>,
    foreign: &Context<'_>,
    w: &DeviceBuffer<'_>,
    prepared: &RoutedGateUpQ8<'_>,
) {
    let mut foreign_out = upload(foreign, &[0xa5; OUTPUT_BYTES]);
    let initial = context.allocated_bytes();
    refuses_without_output_change(foreign, &mut foreign_out, OUTPUT_BYTES, Error::ContextMismatch, |out| {
        context.project_routed_gate_up_prepared(w, prepared, out, RoutedFormat::IQ3_XXS)
    });
    assert_eq!(context.allocated_bytes(), initial);
    foreign_out.release().unwrap();
}

fn refuse_unsupported_formats(
    context: &Context<'_>,
    out: &mut DeviceBuffer<'_>,
    w: &DeviceBuffer<'_>,
    prepared: &RoutedGateUpQ8<'_>,
) {
    for format in [RoutedFormat::IQ4_NL, RoutedFormat::Q2_0] {
        refuses_without_output_change(context, out, OUTPUT_BYTES, Error::UnsupportedProjection, |out| {
            context.project_routed_gate_up_prepared(w, prepared, out, format)
        });
    }
}

fn refusals(context: &Context<'_>, foreign: &Context<'_>, tiny: &Context<'_>) {
    refuse_bad_activation_lengths(context);
    let input = activation(false);
    refuse_foreign_and_tiny_activation(context, foreign, tiny, &input);
    refuse_nonfinite_activation(context, &input);
    let encoded = weights(98, 0);
    assert_eq!(encoded.len(), 627200);
    let x = upload(context, &input);
    let w = upload(context, &encoded);
    let mut out = upload(context, &[0xa5; OUTPUT_BYTES]);
    // Valid preparation remains usable after the three native-status failures.
    let initial = context.allocated_bytes();
    let prepared = context.prepare_routed_gate_up_q8(&x).unwrap();
    assert_eq!(context.allocated_bytes(), initial + PREPARED_BYTES);
    refuse_wrong_sizes(context, &mut out, &w, &prepared);
    refuse_foreign_context(context, foreign, &mut out, &w, &prepared);
    refuse_foreign_weights(context, foreign, &mut out, &encoded, &prepared);
    refuse_foreign_output(context, foreign, &w, &prepared);
    refuse_unsupported_formats(context, &mut out, &w, &prepared);
    assert_eq!(read(&x, INPUT_BYTES), input);
    assert_eq!(read(&w, encoded.len()), encoded);
    prepared.close().unwrap();
    out.release().unwrap();
    w.release().unwrap();
    x.release().unwrap();
    for context in [context, foreign, tiny] {
        assert_eq!(context.allocated_bytes(), 0);
    }
    println!("PREPARED_Q8 REFUSAL PASS prepare=7 project=9 unchanged_sentinels=9");
}

#[test]
#[ignore = "root schedules one changed prepared-Q8 proof on actual Linux GPU"]
fn prepared_routed_gate_up_reuses_exact_native_q8_and_refuses_invalid_owners() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(16 * 1024 * 1024).unwrap();
    let foreign = device.create_context(2 * 1024 * 1024).unwrap();
    let tiny = device.create_context(13123).unwrap();
    for (format, block_bytes, weight_bytes) in [
        (RoutedFormat::IQ3_XXS, 98, 627200),
        (RoutedFormat::IQ3_S, 110, 704000),
        (RoutedFormat::IQ2_S, 82, 524800),
        (RoutedFormat::IQ4_XS, 136, 870400),
    ] {
        assert_eq!(weights(block_bytes, 0).len(), weight_bytes);
        for zero in [false, true] {
            pair(&context, format, block_bytes, zero);
        }
    }
    refusals(&context, &foreign, &tiny);
    context.synchronize().unwrap();
    foreign.synchronize().unwrap();
    tiny.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    assert_eq!(tiny.allocated_bytes(), 0);
    tiny.close().unwrap();
    foreign.close().unwrap();
    context.close().unwrap();
    println!("PREPARED_Q8 COMPLETE exact_words=10240 refusals=16 owned_allocated=0");
}
