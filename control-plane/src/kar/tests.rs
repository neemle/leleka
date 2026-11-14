//! Unit tests of the KAR-2 metadata inspector: the CRC-32 reference, source identity from verified shards in filename
//! order, raw and nested archive inspection with payload corruption detected, and bounded range decoding.

use super::*;
use crate::model::ModelFile;
use crate::{kar_codec, kar_writer};
use std::fs;

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn crc32_matches_iso_hdlc_reference() {
    assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    let first = crc32_step(!0, b"1234");
    assert_eq!(!crc32_step(first, b"56789"), 0xcbf4_3926);
}

fn two_shard_manifest() -> Manifest {
    let sha = |bytes: &[u8]| hex::encode(Sha256::digest(bytes));
    let shard = |name: &str, bytes: &[u8]| ModelFile {
        name: format!("{name}.gguf"),
        url: format!("https://example.invalid/{name}"),
        size: 3,
        sha256: sha(bytes),
    };
    Manifest {
        schema_version: 1,
        files: vec![shard("b", b"def"), shard("a", b"abc")],
    }
}

fn abcdef_summary() -> Summary {
    let mut digest = [0; 32];
    digest.copy_from_slice(&Sha256::digest(b"abcdef"));
    Summary {
        archive_bytes: 1,
        tensor_count: 1,
        total_elements: 1,
        source_total_elements: 1,
        accounted_bpw: 8.0,
        source_digest: digest,
        source_bytes: 6,
        max_planes: 0,
    }
}

#[test]
fn source_identity_uses_verified_shards_in_filename_order() {
    let root = std::env::temp_dir().join(format!("strata-kar-source-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("b.gguf"), b"def").unwrap();
    fs::write(root.join("a.gguf"), b"abc").unwrap();
    let manifest = two_shard_manifest();
    let summary = abcdef_summary();
    verify_source_files(&summary, &manifest, &root).unwrap();
    fs::write(root.join("b.gguf"), b"xyz").unwrap();
    assert!(
        verify_source_files(&summary, &manifest, &root)
            .unwrap_err()
            .contains("SHA-256")
    );
    fs::remove_dir_all(root).unwrap();
}

fn fill_raw_directory(directory: &mut [u8], payload_crc: u32) {
    put_u32(directory, 0, 0);
    directory[4..6].copy_from_slice(&6u16.to_le_bytes());
    directory[6] = 1;
    directory[7] = 1;
    for index in 0..4 {
        put_u64(directory, 8 + index * 8, if index == 0 { 64 } else { 1 });
    }
    put_u64(directory, 48, 64);
    put_u64(directory, 56, 64);
    put_u64(directory, 112, 512);
    put_u64(directory, 120, 256);
    put_u32(directory, 108, payload_crc);
}

fn fill_raw_header(header: &mut [u8]) {
    header[..8].copy_from_slice(b"KARCHIV2");
    put_u32(header, 8, 2);
    put_u32(header, 12, 0x04030201);
    put_u32(header, 16, 256);
    put_u32(header, 20, 192);
    put_u64(header, 24, 256);
    put_u32(header, 32, 1);
    put_u64(header, 40, 448);
    put_u64(header, 48, 7);
    put_u64(header, 56, 512);
    put_u64(header, 64, 768);
    put_u64(header, 72, 64);
    put_u64(header, 88, 64);
    put_u64(header, 120, 256);
    header[96..104].copy_from_slice(&96f64.to_le_bytes());
    header[106] = 1;
}

/// Stores the names/directory digest and the header CRC.
fn seal_header(header: &mut [u8], names: &[u8], directory: &[u8]) {
    let mut digest = Sha256::new();
    digest.update(names);
    digest.update(directory);
    header[160..192].copy_from_slice(&digest.finalize());
    let header_crc = crc32(&header[..192]);
    put_u32(header, 192, header_crc);
}

fn raw_archive() -> Vec<u8> {
    let mut archive = vec![0u8; 768];
    let payload_crc = crc32(&archive[512..]);
    let (header, rest) = archive.split_at_mut(256);
    let (directory, string_and_payload) = rest.split_at_mut(192);
    let names = &mut string_and_payload[..7];
    names.copy_from_slice(b"weight\0");
    fill_raw_directory(directory, payload_crc);
    fill_raw_header(header);
    seal_header(header, names, directory);
    archive
}

fn fill_nested_directory(directory: &mut [u8]) {
    directory[7] = 0;
    put_u64(directory, 8, 32);
    put_u64(directory, 48, 32);
    put_u64(directory, 56, 32);
    directory[42..45].fill(1);
    directory[46..48].copy_from_slice(&32u16.to_le_bytes());
    put_u64(directory, 64, 512);
    put_u64(directory, 72, 2);
    put_u64(directory, 80, 528);
    put_u64(directory, 88, 4);
    put_u64(directory, 96, 544);
    put_u32(directory, 104, 16);
}

fn fill_nested_header(header: &mut [u8]) {
    put_u64(header, 72, 32);
    put_u64(header, 80, 48);
    put_u64(header, 88, 32);
    header[96..104].copy_from_slice(&192f64.to_le_bytes());
    header[104..106].fill(1);
}

fn nested_archive(archive: &[u8]) -> Vec<u8> {
    let mut nested = archive.to_vec();
    let (header, rest) = nested.split_at_mut(256);
    let (directory, string_and_payload) = rest.split_at_mut(192);
    fill_nested_directory(directory);
    fill_nested_header(header);
    seal_header(header, &string_and_payload[..7], directory);
    nested
}

fn assert_raw_archive_summary(path: &std::path::Path) {
    let summary = inspect(path).unwrap();
    assert_eq!(summary.tensor_count, 1);
    assert_eq!(summary.accounted_bpw, 96.0);
    assert_eq!(verify(path).unwrap(), summary);
}

fn assert_raw_archive_range_decodes(path: &std::path::Path) {
    let mut decoder = VerifiedRangeDecoder::open(path).unwrap();
    assert_eq!(decoder.element_count("weight").unwrap(), 64);
    assert_eq!(
        decoder.decode_range("weight", 0, 8, 4).unwrap(),
        vec![0.0; 4]
    );
}

fn assert_nested_archive_detects_payload_corruption(path: &std::path::Path, nested: &mut [u8]) {
    fs::write(path, &*nested).unwrap();
    let summary = inspect(path).unwrap();
    assert_eq!(summary.accounted_bpw, 192.0);
    assert_eq!(verify(path).unwrap(), summary);
    nested[512] ^= 1;
    fs::write(path, &*nested).unwrap();
    assert_eq!(inspect(path).unwrap(), summary);
    assert!(verify(path).unwrap_err().contains("payload CRC"));
}

#[test]
fn inspects_a_raw_archive_and_rejects_corruption() {
    let mut archive = raw_archive();
    let path = std::env::temp_dir().join(format!("strata-kar-test-{}", std::process::id()));
    fs::write(&path, &archive).unwrap();
    assert_raw_archive_summary(&path);
    assert_raw_archive_range_decodes(&path);
    let mut nested = nested_archive(&archive);
    assert_nested_archive_detects_payload_corruption(&path, &mut nested);

    archive[300] ^= 1;
    fs::write(&path, &archive).unwrap();
    assert!(inspect(&path).unwrap_err().contains("digest"));
    archive.truncate(767);
    fs::write(&path, &archive).unwrap();
    assert!(inspect(&path).unwrap_err().contains("length"));
    fs::remove_file(path).unwrap();
}

fn range_source() -> kar_writer::SourceIdentity<'static> {
    kar_writer::SourceIdentity {
        name: "range-fixture",
        architecture: "synthetic",
        builder: "strata-next/kar-range-test",
        digest: Sha256::digest(b"source").into(),
        total_elements: 96,
        bytes: 384,
    }
}

fn write_range_fixture(path: &std::path::Path) {
    let weights = [-1.0f32, -0.25, 0.25, 1.0].repeat(24);
    let encoded = kar_codec::encode_with_boundaries(&weights, 32, &[-0.5, 0.0, 0.5], 2).unwrap();
    let book1 = [0xb800u16, 0x3800];
    let book2 = [0xba00u16, 0xb400, 0x3400, 0x3a00];
    let books: [&[u16]; 2] = [&book1, &book2];
    let planes = encoded.planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let source = range_source();
    let tensor = [kar_writer::Tensor {
        name: "expert",
        dims: &[96],
        source_dtype: 0,
        source_digest: Sha256::digest(b"weights").into(),
        source_offset: 0,
        data: kar_writer::TensorData::Nested {
            group: 32,
            nesting: 0,
            planes_min: 1,
            planes_max: 2,
            scales: &encoded.scales,
            books: &books,
            planes: &planes,
        },
    }];
    kar_writer::write_archive(path, &source, &tensor).unwrap();
}

#[test]
fn bounded_archive_range_decode_crosses_scale_and_plane_groups() {
    let path = std::env::temp_dir().join(format!("strata-kar-range-{}.kar", std::process::id()));
    let _ = fs::remove_file(&path);
    write_range_fixture(&path);
    let full = decode_preview_tensor(&path, "expert", 2).unwrap();
    for (start, count) in [(0, 1), (27, 10), (31, 34), (64, 32), (95, 1)] {
        assert_eq!(
            decode_tensor_range(&path, "expert", 2, start, count).unwrap(),
            full[start..start + count]
        );
    }
    assert!(decode_tensor_range(&path, "expert", 2, 96, 1).is_err());
    assert!(decode_tensor_range(&path, "expert", 2, 0, 0).is_err());
    fs::remove_file(path).unwrap();
}
