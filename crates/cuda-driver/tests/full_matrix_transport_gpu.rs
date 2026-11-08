//! Changed complete-matrix transport versus the previously admitted 64-row calls.
//! This is geometry/transport proof, not full-model quality or throughput.
#![cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat as D, DeviceBuffer, Driver, ProjectionKind as K, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape, RoutedFormat as R,
};

#[derive(Clone, Copy)]
enum Format {
    Common(K, usize, usize),
    Q5,
    Q6,
    Bf16,
}
fn upload<'a>(c: &'a Context<'_>, bytes: &[u8]) -> DeviceBuffer<'a> {
    let mut buffer = c.allocate(bytes.len()).unwrap();
    buffer.copy_from(bytes).unwrap();
    buffer
}
/// The format and the rows and columns of one projected matrix.
#[derive(Clone, Copy)]
struct ProjectedMatrix {
    format: Format,
    rows: usize,
    columns: usize,
}
fn project(
    c: &Context<'_>,
    matrix: ProjectedMatrix,
    w: &DeviceBuffer<'_>,
    x: &DeviceBuffer<'_>,
    y: &mut DeviceBuffer<'_>,
) {
    let ProjectedMatrix { format, rows, columns } = matrix;
    match format {
        Format::Common(kind, _, _) => c.project_q8_1(w, x, y, ProjectionSpec { rows, columns, kind }),
        Format::Q5 => c.q5_k_q8_1(w, x, y, Q5KProjectionShape { rows, columns }),
        Format::Q6 => c.q6_k_q8_1(w, x, y, Q6KProjectionShape { rows, columns }),
        Format::Bf16 => c.bf16_f32(w, x, y, Bf16ProjectionShape { rows, columns }),
    }
    .unwrap();
}
fn format_geometry(format: Format) -> (usize, usize) {
    match format {
        Format::Common(_, e, b) => (e, b),
        Format::Q5 => (256, 176),
        Format::Q6 => (256, 210),
        Format::Bf16 => (1, 2),
    }
}
fn fill_block(format: Format, (row, block): (usize, usize), bytes: &mut [u8]) {
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = ((row * 17 + block * 29 + i * 37 + 11) % 256) as u8;
    }
    match format {
        Format::Bf16 => {
            let value = ((row + block * 3) % 17) as f32 / 16. - 0.5;
            bytes.copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        Format::Q6 => bytes[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()),
        _ => {
            bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            if matches!(format, Format::Q5 | Format::Common(K::Dense(D::Q4_K), _, _)) {
                bytes[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
            }
        }
    }
}
fn encode_matrix(format: Format, rows: usize, stride: usize, block_bytes: usize) -> Vec<u8> {
    let mut encoded = vec![0; rows * stride];
    for (row, bytes) in encoded.chunks_exact_mut(stride).enumerate() {
        for (block, bytes) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            fill_block(format, (row, block), bytes);
        }
    }
    encoded
}
fn activation_bytes(columns: usize, zero: bool) -> Vec<u8> {
    (0..columns)
        .flat_map(|i| {
            let value =
                if zero { if i.is_multiple_of(2) { -0.0f32 } else { 0.0 } } else { ((i % 31) as f32 - 15.) / 8. };
            value.to_le_bytes()
        })
        .collect()
}
/// The previously admitted path: the same matrix projected in tiles of at most 64 rows.
fn legacy_tiles(c: &Context<'_>, format: Format, x: &DeviceBuffer<'_>, matrix: (&[u8], usize, usize)) -> Vec<u8> {
    let (encoded, rows, columns) = matrix;
    let stride = encoded.len() / rows;
    let mut legacy = Vec::with_capacity(rows * 4);
    for first in (0..rows).step_by(64) {
        let count = (rows - first).min(64);
        let tile = upload(c, &encoded[first * stride..(first + count) * stride]);
        let mut tile_output = upload(c, &vec![0x5a; count * 4]);
        project(c, ProjectedMatrix { format, rows: count, columns }, &tile, x, &mut tile_output);
        let mut bytes = vec![0; count * 4];
        tile_output.copy_to(&mut bytes).unwrap();
        legacy.extend_from_slice(&bytes);
        tile_output.release().unwrap();
        tile.release().unwrap();
    }
    legacy
}
fn assert_words_match(actual: &[u8], legacy: &[u8], name: &str, zero: bool) {
    for (i, (a, b)) in actual.as_chunks::<4>().0.iter().zip(legacy.as_chunks::<4>().0.iter()).enumerate() {
        let a = u32::from_le_bytes(*a);
        let b = u32::from_le_bytes(*b);
        assert!(f32::from_bits(a).is_finite(), "{name} row{i} nonfinite");
        assert_eq!(a, b, "{name} row{i} zero={zero}");
    }
}
fn assert_preserved(buffer: &DeviceBuffer<'_>, expected: &[u8]) {
    let mut preserved = vec![0; expected.len()];
    buffer.copy_to(&mut preserved).unwrap();
    assert_eq!(preserved, expected);
}
fn compare(c: &Context<'_>, format: Format, name: &str, (rows, columns): (usize, usize), zero: bool) {
    let (elements, block_bytes) = format_geometry(format);
    let stride = columns / elements * block_bytes;
    let encoded = encode_matrix(format, rows, stride, block_bytes);
    let activation = activation_bytes(columns, zero);
    let x = upload(c, &activation);
    let whole = upload(c, &encoded);
    let mut output = upload(c, &vec![0xa5; rows * 4]);
    project(c, ProjectedMatrix { format, rows, columns }, &whole, &x, &mut output);
    let mut actual = vec![0; rows * 4];
    output.copy_to(&mut actual).unwrap();
    let legacy = legacy_tiles(c, format, &x, (&encoded, rows, columns));
    assert_words_match(&actual, &legacy, name, zero);
    assert_preserved(&whole, &encoded);
    assert_preserved(&x, &activation);
    output.release().unwrap();
    whole.release().unwrap();
    x.release().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    println!("FULL_MATRIX PASS {name} rows={rows} columns={columns} zero={zero} exact_words={rows}");
}

#[test]
#[ignore = "root schedules changed transport proof on actual Linux GPU"]
fn complete_selected_matrices_match_legacy_64_row_bits() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(128 * 1024 * 1024).unwrap();
    let cases = [
        ("routed-gu-iq3xxs", Format::Common(K::Routed(R::IQ3_XXS), 256, 98), 640, 2560),
        ("routed-gu-iq3s", Format::Common(K::Routed(R::IQ3_S), 256, 110), 640, 2560),
        ("routed-gu-iq2s", Format::Common(K::Routed(R::IQ2_S), 256, 82), 640, 2560),
        ("routed-gu-iq4xs", Format::Common(K::Routed(R::IQ4_XS), 256, 136), 640, 2560),
        ("routed-down-iq4nl", Format::Common(K::Routed(R::IQ4_NL), 32, 18), 2560, 640),
        ("routed-down-q2", Format::Common(K::Routed(R::Q2_0), 64, 18), 2560, 640),
        ("shared-gu-q4k", Format::Common(K::Dense(D::Q4_K), 256, 144), 640, 2560),
        ("shared-gu-q5k", Format::Q5, 640, 2560),
        ("shared-gu-q6k", Format::Q6, 640, 2560),
        ("shared-gu-iq4xs", Format::Common(K::Dense(D::IQ4_XS), 256, 136), 640, 2560),
        ("shared-down-iq4nl", Format::Common(K::Dense(D::IQ4_NL), 32, 18), 2560, 640),
        ("shared-down-q8", Format::Common(K::Dense(D::Q8_0), 32, 34), 2560, 640),
        ("dense-q6-qsa-q", Format::Q6, 12288, 2560),
        ("dense-q5-gdn-qkv", Format::Q5, 10240, 2560),
        ("dense-q4-qsa-out", Format::Common(K::Dense(D::Q4_K), 256, 144), 2560, 6144),
        ("dense-bf16-gdn-z", Format::Bf16, 6144, 2560),
    ];
    for (name, format, rows, columns) in cases {
        compare(&context, format, name, (rows, columns), false);
        compare(&context, format, name, (rows, columns), true);
    }
}
