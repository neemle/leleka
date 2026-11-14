//! Unit tests of the KAR writer: a NESTED section streams out canonically and corruption is rejected, a RAW tensor
//! streams across a buffer boundary, the consuming writer removes its staged input only after a verified copy, and the
//! archive bytes match the pinned reference writer.

use super::*;
use std::path::PathBuf;

const BOOK1: [u16; 2] = [0xbc00, 0x3c00];
const BOOK2: [u16; 4] = [0xbe00, 0xb800, 0x3800, 0x3e00];
const BOOKS: [&[u16]; 2] = [&BOOK1, &BOOK2];
const PLANE1: [u32; 1] = [0xaaaa_aaaa];
const PLANE2: [u32; 1] = [0x5555_5555];
const PLANES: [&[u32]; 2] = [&PLANE1, &PLANE2];
const SPOOL_PREFIX: usize = 11;

fn tmp(prefix: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!("{prefix}-{}.{ext}", std::process::id()))
}

fn weights_digest() -> [u8; 32] {
    Sha256::digest(b"weights").into()
}

fn f32_ramp() -> Vec<u8> {
    (0..32u32)
        .flat_map(|value| (value as f32).to_le_bytes())
        .collect()
}

fn identity<'a>(
    name: &'a str,
    builder: &'a str,
    digest: [u8; 32],
    elements: u64,
    bytes: usize,
) -> SourceIdentity<'a> {
    SourceIdentity {
        name,
        architecture: "qwen35",
        builder,
        digest,
        total_elements: elements,
        bytes: bytes as u64,
    }
}

fn tensor<'a>(
    name: &'a str,
    dims: &'a [u64],
    dtype: u8,
    digest: [u8; 32],
    data: TensorData<'a>,
) -> Tensor<'a> {
    Tensor {
        name,
        dims,
        source_dtype: dtype,
        source_digest: digest,
        source_offset: 0,
        data,
    }
}

fn nested_data(scales: &'static [u16]) -> TensorData<'static> {
    TensorData::Nested {
        group: 32,
        nesting: 0,
        planes_min: 1,
        planes_max: 2,
        scales,
        books: &BOOKS,
        planes: &PLANES,
    }
}

fn nested_tensor<'a>(name: &'a str, scales: &'static [u16]) -> Tensor<'a> {
    tensor(name, &[32], 1, weights_digest(), nested_data(scales))
}

fn raw_file(path: &Path, offset: u64, bytes: usize) -> TensorData<'_> {
    TensorData::RawFile {
        path,
        offset,
        bytes: bytes as u64,
    }
}

fn nested_file_tensor(spool: &Path, section_bytes: usize, digest: [u8; 32]) -> [Tensor<'_>; 1] {
    let data = TensorData::NestedFile {
        group: 32,
        nesting: 0,
        planes_min: 1,
        planes_max: 2,
        levels: 2,
        path: spool,
        offset: SPOOL_PREFIX as u64,
        bytes: section_bytes as u64,
        digest,
    };
    [tensor("expert", &[32], 1, weights_digest(), data)]
}

fn section_of(reference: &[u8]) -> &[u8] {
    let field = |at: usize| {
        u64::from_le_bytes(reference[256 + at..256 + at + 8].try_into().unwrap()) as usize
    };
    let (offset, bytes) = (field(112), field(120));
    &reference[offset..offset + bytes]
}

fn assert_native_section(nested: &Tensor<'_>, section: &[u8]) {
    let native_spool = tmp("strata-nested-native-spool", "bin");
    let _ = fs::remove_file(&native_spool);
    let native_section = write_nested_section(&native_spool, nested).unwrap();
    assert_eq!(native_section.bytes, section.len() as u64);
    assert_eq!(fs::read(&native_spool).unwrap(), section);
    let expected_digest: [u8; 32] = Sha256::digest(section).into();
    assert_eq!(native_section.digest, expected_digest);
    fs::remove_file(native_spool).unwrap();
}

fn spool_with_prefix(section: &[u8]) -> Vec<u8> {
    let mut spool_bytes = vec![0xabu8; SPOOL_PREFIX];
    spool_bytes.extend_from_slice(section);
    spool_bytes
}

struct Spool<'a> {
    streamed: &'a Path,
    source: &'a SourceIdentity<'a>,
    path: &'a Path,
    section_bytes: usize,
}

impl<'a> Spool<'a> {
    fn new(
        streamed: &'a Path,
        source: &'a SourceIdentity<'a>,
        path: &'a Path,
        section_bytes: usize,
    ) -> Self {
        Self {
            streamed,
            source,
            path,
            section_bytes,
        }
    }

    fn assert_rejected(&self, bytes: &[u8], digest: [u8; 32], expected: &str) {
        fs::write(self.path, bytes).unwrap();
        let tensors = nested_file_tensor(self.path, self.section_bytes, digest);
        let error = write_archive(self.streamed, self.source, &tensors).unwrap_err();
        assert!(error.contains(expected));
        assert!(!self.streamed.exists());
    }
}

fn assert_corruptions_rejected(spool: &Spool<'_>, section: &[u8], digest: [u8; 32]) {
    let mut bytes = spool_with_prefix(section);
    let body = SPOOL_PREFIX..SPOOL_PREFIX + section.len();
    bytes[11] = 0;
    bytes[12] = 0x7c;
    spool.assert_rejected(&bytes, digest, "non-finite f16 scale");
    bytes[body.clone()].copy_from_slice(section);
    bytes[13] = 1;
    spool.assert_rejected(&bytes, digest, "nonzero padding");
    bytes[body].copy_from_slice(section);
    spool.assert_rejected(&bytes, [0; 32], "nested section digest mismatch");
}

fn nested_source() -> SourceIdentity<'static> {
    let digest = Sha256::digest(b"source").into();
    identity("nested-fixture", "strata-next-test", digest, 32, 6)
}

#[test]
fn streams_canonical_nested_section_and_rejects_corruption() {
    let source = nested_source();
    let original = tmp("strata-nested", "kar");
    let streamed = tmp("strata-nested-stream", "kar");
    let spool = tmp("strata-nested-spool", "bin");
    let _ = fs::remove_file(&original);
    let _ = fs::remove_file(&streamed);
    let nested = [nested_tensor("expert", &[0x3c00])];
    write_archive(&original, &source, &nested).unwrap();
    let reference = fs::read(&original).unwrap();
    let section = section_of(&reference);
    assert_native_section(&nested[0], section);
    fs::write(&spool, spool_with_prefix(section)).unwrap();
    let digest: [u8; 32] = Sha256::digest(section).into();
    let tensors = nested_file_tensor(&spool, section.len(), digest);
    write_archive(&streamed, &source, &tensors).unwrap();
    assert_eq!(fs::read(&streamed).unwrap(), reference);
    fs::remove_file(&streamed).unwrap();
    let rejected = Spool::new(&streamed, &source, &spool, section.len());
    assert_corruptions_rejected(&rejected, section, digest);
    fs::remove_file(original).unwrap();
    fs::remove_file(spool).unwrap();
}

#[test]
fn streams_raw_tensor_across_buffer_boundary() {
    let raw = vec![0x5au8; 1_048_580];
    let digest: [u8; 32] = Sha256::digest(&raw).into();
    let source = identity(
        "large-synthetic",
        "strata-next-test",
        digest,
        262_145,
        raw.len(),
    );
    let input = tmp("strata-kar-large", "bin");
    let output = tmp("strata-kar-large", "kar");
    let _ = fs::remove_file(&output);
    fs::write(&input, &raw).unwrap();
    let tensors = [tensor(
        "large",
        &[262_145],
        0,
        digest,
        raw_file(&input, 0, raw.len()),
    )];
    let summary = write_archive(&output, &source, &tensors).unwrap();
    assert_eq!(summary.tensor_count, 1);
    assert_eq!(summary.total_elements, 262_145);
    assert_eq!(kar::verify(&output).unwrap(), summary);
    fs::remove_file(output).unwrap();
    fs::remove_file(input).unwrap();
}

#[test]
fn consuming_writer_removes_staged_input_after_verified_copy() {
    let raw = f32_ramp();
    let root = std::env::temp_dir().join(format!("strata-kar-consume-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let input = root.join("section.bin");
    let output = root.join("archive.kar");
    fs::write(&input, &raw).unwrap();
    let digest: [u8; 32] = Sha256::digest(&raw).into();
    let source = identity("synthetic", "consume-test", digest, 32, raw.len());
    let tensors = [tensor(
        "raw",
        &[32],
        0,
        digest,
        raw_file(&input, 0, raw.len()),
    )];
    let summary = write_archive_consuming_files(&output, &source, &tensors).unwrap();
    assert!(!input.exists());
    assert_eq!(kar::verify(&output).unwrap(), summary);
    fs::remove_dir_all(root).unwrap();
}

fn reference_source(raw: &[u8]) -> SourceIdentity<'static> {
    let mut source_bytes = raw.to_vec();
    source_bytes.extend_from_slice(b"weights");
    identity(
        "synthetic",
        "kar_container.py/2",
        Sha256::digest(&source_bytes).into(),
        64,
        source_bytes.len(),
    )
}

fn assert_pinned_archive(
    path: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
) -> Vec<u8> {
    let summary = write_archive(path, source, tensors).unwrap();
    assert_eq!(summary.archive_bytes, 1280);
    assert_eq!(summary.tensor_count, 2);
    assert_eq!(summary.accounted_bpw, 160.0);
    let archive = fs::read(path).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&archive)),
        "013d3daa3f8ee70feb7045eee29390cb51e16d2a8558444cc8d6cbb91918f4f2"
    );
    assert!(write_archive(path, source, tensors).is_err());
    archive
}

fn assert_stale_part_kept(other: &Path, source: &SourceIdentity<'_>, tensors: &[Tensor<'_>]) {
    let stale = other.with_file_name(format!(
        "{}.part",
        other.file_name().unwrap().to_string_lossy()
    ));
    fs::write(&stale, b"previous work").unwrap();
    assert!(write_archive(other, source, tensors).is_err());
    assert_eq!(fs::read(&stale).unwrap(), b"previous work");
    fs::remove_file(stale).unwrap();
}

fn assert_bad_scale_rejected(other: &Path, source: &SourceIdentity<'_>) {
    let invalid = [nested_tensor("bad-scale", &[0x7c00])];
    let error = write_archive(other, source, &invalid).unwrap_err();
    assert!(error.contains("non-finite f16 scale"));
    assert!(!other.exists());
}

fn streamed_tensors<'a>(raw_file_path: &'a Path, raw: &[u8]) -> [Tensor<'a>; 2] {
    let norm = tensor(
        "norm",
        &[32],
        0,
        Sha256::digest(raw).into(),
        raw_file(raw_file_path, 17, raw.len()),
    );
    [norm, nested_tensor("expert", &[0x3c00])]
}

fn assert_corrupt_raw_rejected(
    source: &SourceIdentity<'_>,
    raw_file_path: &Path,
    mut padded_raw: Vec<u8>,
    raw: &[u8],
) {
    padded_raw[17] ^= 1;
    fs::write(raw_file_path, padded_raw).unwrap();
    let corrupt = tmp("strata-kar-corrupt", "kar");
    let _ = fs::remove_file(&corrupt);
    let tensors = streamed_tensors(raw_file_path, raw);
    let error = write_archive(&corrupt, source, &tensors).unwrap_err();
    assert!(error.contains("RAW source digest mismatch"));
    assert!(!corrupt.exists());
}

fn assert_streamed_matches(source: &SourceIdentity<'_>, raw: &[u8], archive: &[u8]) {
    let raw_file_path = tmp("strata-kar-raw-input", "bin");
    let mut padded_raw = vec![0u8; 17];
    padded_raw.extend_from_slice(raw);
    fs::write(&raw_file_path, &padded_raw).unwrap();
    let streamed = tmp("strata-kar-streamed", "kar");
    let _ = fs::remove_file(&streamed);
    write_archive(&streamed, source, &streamed_tensors(&raw_file_path, raw)).unwrap();
    assert_eq!(fs::read(&streamed).unwrap(), archive);
    assert_corrupt_raw_rejected(source, &raw_file_path, padded_raw, raw);
    fs::remove_file(streamed).unwrap();
    fs::remove_file(raw_file_path).unwrap();
}

#[test]
fn archive_bytes_match_pinned_koference_reference_writer() {
    // Oracle: koference 806d2398, r08/code/kar_container.py, RAW + NESTED fixture.
    let raw = f32_ramp();
    let source = reference_source(&raw);
    let norm = tensor(
        "norm",
        &[32],
        0,
        Sha256::digest(&raw).into(),
        TensorData::Raw(&raw),
    );
    let tensors = [norm, nested_tensor("expert", &[0x3c00])];
    let path = tmp("strata-kar-writer", "kar");
    let _ = fs::remove_file(&path);
    let archive = assert_pinned_archive(&path, &source, &tensors);
    let other = tmp("strata-kar-stale", "kar");
    assert_stale_part_kept(&other, &source, &tensors);
    assert_bad_scale_rejected(&other, &source);
    assert_streamed_matches(&source, &raw, &archive);
    fs::remove_file(path).unwrap();
}
