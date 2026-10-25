//! Closed PLE Key full projection against unchanged 64-row projection calls.
//! Geometry/transport equality only; no serving-state, model-quality or speed claim.
#![cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DeviceBuffer, Driver};

const ROWS: usize = 10240;
const COLUMNS: usize = 2560;
const STRIDE: usize = 5120;
const WEIGHT_BYTES: usize = 52428800;
const INPUT_BYTES: usize = 10240;
const OUTPUT_BYTES: usize = 40960;
const TILE_ROWS: usize = 64;
const TILE_BYTES: usize = 327680;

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

// Literal independent row/column pattern from the retained BF16 transport
// fixture. Every value is an exactly representable multiple of 1/16; truncating
// its F32 encoding to BF16 therefore introduces no fixture rounding ambiguity.
fn weights() -> Vec<u8> {
    let mut encoded = vec![0; WEIGHT_BYTES];
    for (row, bytes) in encoded.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
        for (column, bytes) in bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let value = ((row + column * 3) % 17) as f32 / 16. - 0.5;
            bytes.copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    encoded
}

fn activation(zero: bool) -> Vec<u8> {
    (0..COLUMNS)
        .flat_map(|column| {
            let value = if zero {
                if column.is_multiple_of(2) {
                    -0.0f32
                } else {
                    0.0
                }
            } else {
                ((column % 31) as f32 - 15.) / 8.
            };
            value.to_le_bytes()
        })
        .collect()
}

fn project(
    context: &Context<'_>,
    weights: &DeviceBuffer<'_>,
    input: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    rows: usize,
) {
    context
        .bf16_f32(
            weights,
            input,
            output,
            Bf16ProjectionShape {
                rows,
                columns: COLUMNS,
            },
        )
        .unwrap();
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

fn compare(context: &Context<'_>, whole: &DeviceBuffer<'_>, encoded: &[u8], zero: bool) {
    let input = activation(zero);
    let x = upload(context, &input);
    let mut output = upload(context, &[0xa5; OUTPUT_BYTES]);
    let initial = context.allocated_bytes();
    project(context, whole, &x, &mut output, ROWS);
    assert_eq!(context.allocated_bytes(), initial);
    let actual = read(&output, OUTPUT_BYTES);
    let mut legacy = Vec::with_capacity(OUTPUT_BYTES);
    for first in (0..ROWS).step_by(TILE_ROWS) {
        let tile = upload(
            context,
            &encoded[first * STRIDE..(first + TILE_ROWS) * STRIDE],
        );
        let mut tile_output = upload(context, &[0x5a; TILE_ROWS * 4]);
        assert_eq!(
            context.allocated_bytes(),
            initial + TILE_BYTES + TILE_ROWS * 4
        );
        project(context, &tile, &x, &mut tile_output, TILE_ROWS);
        legacy.extend_from_slice(&read(&tile_output, TILE_ROWS * 4));
        tile_output.release().unwrap();
        tile.release().unwrap();
        assert_eq!(context.allocated_bytes(), initial);
    }
    assert_eq!(actual.len(), OUTPUT_BYTES);
    assert_eq!(legacy.len(), OUTPUT_BYTES);
    for (row, (actual, reference)) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(legacy.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let actual = word(actual);
        let reference = word(reference);
        assert!(f32::from_bits(actual).is_finite(), "whole row{row}");
        assert!(f32::from_bits(reference).is_finite(), "legacy row{row}");
        assert_eq!(actual, reference, "PLE Key zero={zero} row={row}");
    }
    assert_eq!(&actual[OUTPUT_BYTES - 4..], &legacy[OUTPUT_BYTES - 4..]);
    assert_eq!(read(&x, INPUT_BYTES), input);
    assert_eq!(read(whole, WEIGHT_BYTES), encoded);
    output.release().unwrap();
    x.release().unwrap();
    assert_eq!(context.allocated_bytes(), WEIGHT_BYTES);
    println!("PLE_KEY_BULK PASS zero={zero} tiles=160 exact_words=10240");
}

fn late_nonfinite(context: &Context<'_>, whole: &mut DeviceBuffer<'_>, encoded: &mut [u8]) {
    // Last row, last column; ordinary activation there is exactly +0.25.
    encoded[WEIGHT_BYTES - 2..].copy_from_slice(&0x7fc1u16.to_le_bytes());
    whole.copy_from(encoded).unwrap();
    let input = activation(false);
    assert_eq!(word(&input[INPUT_BYTES - 4..]), 0.25f32.to_bits());
    let x = upload(context, &input);
    let mut output = upload(context, &[0xa5; OUTPUT_BYTES]);
    let initial = context.allocated_bytes();
    // Existing raw BF16 API attests completed execution, NOT finite output.
    // Success below must not be misreported as a driver NonFinite refusal.
    project(context, whole, &x, &mut output, ROWS);
    let actual = read(&output, OUTPUT_BYTES);
    let tile = upload(context, &encoded[WEIGHT_BYTES - TILE_BYTES..]);
    let mut tile_output = upload(context, &[0x5a; TILE_ROWS * 4]);
    project(context, &tile, &x, &mut tile_output, TILE_ROWS);
    let legacy = read(&tile_output, TILE_ROWS * 4);
    assert_eq!(
        context.allocated_bytes(),
        initial + TILE_BYTES + TILE_ROWS * 4
    );
    assert!(
        actual[..OUTPUT_BYTES - 4]
            .as_chunks::<4>()
            .0
            .iter()
            .all(|bytes| f32::from_bits(word(bytes)).is_finite())
    );
    assert!(f32::from_bits(word(&actual[OUTPUT_BYTES - 4..])).is_nan());
    for (actual, reference) in actual[OUTPUT_BYTES - TILE_ROWS * 4..OUTPUT_BYTES - 4]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(legacy[..TILE_ROWS * 4 - 4].as_chunks::<4>().0.iter())
    {
        assert!(f32::from_bits(word(reference)).is_finite());
        assert_eq!(word(actual), word(reference));
    }
    assert!(f32::from_bits(word(&legacy[TILE_ROWS * 4 - 4..])).is_nan());
    assert!(
        !actual
            .as_chunks::<4>()
            .0
            .iter()
            .all(|bytes| f32::from_bits(word(bytes)).is_finite())
    );
    assert_eq!(read(&x, INPUT_BYTES), input);
    assert_eq!(read(whole, WEIGHT_BYTES), encoded);
    tile_output.release().unwrap();
    tile.release().unwrap();
    output.release().unwrap();
    x.release().unwrap();
    assert_eq!(context.allocated_bytes(), WEIGHT_BYTES);
    // Full finite validation must reject this vector before typed PLE publish.
    // No production state/transaction is exposed or simulated by this fixture.
    println!("PLE_KEY_BULK LATE_NAN PASS finite_prefix=10239 usable_finite_vector=false");
}

#[test]
#[ignore = "root schedules one closed PLE Key full-matrix proof on actual Linux GPU"]
fn ple_key_full_matrix_matches_160_legacy_tiles_and_exposes_late_nonfinite() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(128 * 1024 * 1024).unwrap();
    let mut encoded = weights();
    assert_eq!(encoded.len(), ROWS * COLUMNS * 2);
    let mut whole = upload(&context, &encoded);
    for zero in [false, true] {
        compare(&context, &whole, &encoded, zero);
    }
    late_nonfinite(&context, &mut whole, &mut encoded);
    whole.release().unwrap();
    context.synchronize().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    println!("PLE_KEY_BULK COMPLETE exact_words=20480 late_nan=1 owned_allocated=0");
}
