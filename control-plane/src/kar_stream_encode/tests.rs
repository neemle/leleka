//! Unit tests of the bounded-memory section encoder: a streamed section matches the section of the existing writer and
//! forms a verified archive, and an IQ3 section keeps its source and virtual F32 identity across chunks.

use super::*;
use crate::{iq3_s, kar, kar_writer};
use std::io::Cursor;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

fn two_level_calibration() -> kar_codec::Calibration {
    kar_codec::Calibration {
        boundaries: vec![-0.5, 0.0, 0.5],
        books: vec![vec![0xb800, 0x3800], vec![0xba00, 0xb400, 0x3400, 0x3a00]],
    }
}

fn nested_tensor<'a>(
    source_digest: [u8; 32],
    data: kar_writer::TensorData<'a>,
) -> kar_writer::Tensor<'a> {
    kar_writer::Tensor {
        name: "expert",
        dims: &[33],
        source_dtype: 0,
        source_digest,
        source_offset: 0,
        data,
    }
}

fn write_reference_section(
    path: &Path,
    source_digest: [u8; 32],
    weights: &[f32],
    calibration: &kar_codec::Calibration,
) {
    let expected =
        kar_codec::encode_with_boundaries(weights, 32, &calibration.boundaries, 2).unwrap();
    let books = calibration
        .books
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let planes = expected
        .planes
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();
    let data = kar_writer::TensorData::Nested {
        group: 32,
        nesting: 0,
        planes_min: 1,
        planes_max: 2,
        scales: &expected.scales,
        books: &books,
        planes: &planes,
    };
    kar_writer::write_nested_section(path, &nested_tensor(source_digest, data)).unwrap();
}

fn write_archive_of_section(
    archive: &Path,
    output: &Path,
    streamed: &SectionResult,
    source_digest: [u8; 32],
    source_bytes: u64,
) {
    let data = kar_writer::TensorData::NestedFile {
        group: 32,
        nesting: 0,
        planes_min: 1,
        planes_max: 2,
        levels: 2,
        path: output,
        offset: 0,
        bytes: streamed.bytes,
        digest: streamed.digest,
    };
    let identity = kar_writer::SourceIdentity {
        name: "streamed-test",
        architecture: "synthetic",
        builder: "test-streamed-g32-l2",
        digest: source_digest,
        total_elements: 33,
        bytes: source_bytes,
    };
    kar_writer::write_archive(archive, &identity, &[nested_tensor(source_digest, data)]).unwrap();
}

fn temp_root(prefix: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        unique_nanos()
    ))
}

fn square_wave_bytes(weights: &[f32]) -> Vec<u8> {
    weights
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Encodes `source` through the streamed encoder as `kind` with `elements` weights.
fn encode_bytes(source: &[u8], kind: u32, elements: u64, output: &Path) -> SectionResult {
    let span = TensorSpan {
        absolute_offset: 0,
        source_kind: kind,
        source_bytes: source.len() as u64,
        elements,
    };
    encode_section(
        &mut Cursor::new(source),
        span,
        &two_level_calibration(),
        output,
    )
    .unwrap()
}

fn write_reference_in(root: &Path, source_digest: [u8; 32], weights: &[f32]) -> std::path::PathBuf {
    let reference = root.join("reference.section");
    write_reference_section(&reference, source_digest, weights, &two_level_calibration());
    reference
}

#[test]
fn streamed_section_matches_existing_writer_and_forms_verified_archive() {
    let root = temp_root("strata-stream-section");
    fs::create_dir(&root).unwrap();
    let weights = (0..33)
        .map(|number| [-1.0f32, -0.25, 0.25, 1.0][number % 4])
        .collect::<Vec<_>>();
    let source = square_wave_bytes(&weights);
    let source_digest: [u8; 32] = Sha256::digest(&source).into();
    let reference = write_reference_in(&root, source_digest, &weights);
    let output = root.join("streamed.section");
    let streamed = encode_bytes(&source, 0, weights.len() as u64, &output);
    assert_eq!(fs::read(&output).unwrap(), fs::read(&reference).unwrap());
    assert_eq!(streamed.source_digest, source_digest);
    assert_eq!(streamed.derived_digest, source_digest);
    assert!(streamed.relative_l2.is_finite());
    let archive = root.join("model.kar");
    write_archive_of_section(
        &archive,
        &output,
        &streamed,
        source_digest,
        source.len() as u64,
    );
    assert_eq!(kar::verify(&archive).unwrap().tensor_count, 1);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn iq3_section_preserves_source_and_virtual_f32_identity_across_chunks() {
    let mut block = [0u8; iq3_s::BLOCK_BYTES];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let source = block.repeat(257);
    let path = temp_root("strata-iq3-stream").with_extension("section");
    let elements = (257 * iq3_s::BLOCK_ELEMENTS) as u64;
    let result = encode_bytes(&source, 21, elements, &path);
    let source_digest = Sha256::digest(&source);
    assert_eq!(result.source_digest.as_slice(), source_digest.as_slice());
    let virtual_f32 = 1.0f32.to_le_bytes().repeat(257 * iq3_s::BLOCK_ELEMENTS);
    let derived_digest = Sha256::digest(&virtual_f32);
    assert_eq!(result.derived_digest.as_slice(), derived_digest.as_slice());
    assert_eq!(result.relative_l2, 0.25);
    fs::remove_file(path).unwrap();
}
