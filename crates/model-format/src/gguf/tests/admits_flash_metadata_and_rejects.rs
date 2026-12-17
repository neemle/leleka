//! Tests of tests by topic (moved out of the test file by STRA-338):
//! admits_flash_metadata_and_rejects_incompatible_profiles, inspects_header_and_rejects_truncated_payload,
//! indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts,
//! owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks ....

use super::{
    Digest, OwnedFixture, STREAM_BUFFER_BYTES, Sha256, VerifiedGgufFile, check_flash_next_profile, header_kernel_set,
    inspect, kernel_set_refusal, refusal_of_declared_set, string, tensor_index, tensor_sha256,
};
use leleka_model_profile::KernelSet;

type ProfileEntries = Vec<(&'static str, u32, Vec<u8>)>;

const PROFILE_FIELDS: [(&str, u32); 6] = [
    ("qwen4exp.block_count", 48u32),
    ("qwen4exp.embedding_length", 2560),
    ("qwen4exp.attention.head_count", 24),
    ("qwen4exp.attention.head_count_kv", 2),
    ("qwen4exp.expert_count", 512),
    ("qwen4exp.expert_used_count", 10),
];

fn good_profile() -> ProfileEntries {
    PROFILE_FIELDS.iter().map(|(k, v)| (*k, 4, v.to_le_bytes().to_vec())).collect()
}

fn write_profile(path: &std::path::Path, entries: ProfileEntries) {
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(0u64.to_le_bytes());
    data.extend((entries.len() as u64 + 1).to_le_bytes());
    string(&mut data, "general.architecture");
    data.extend(8u32.to_le_bytes());
    string(&mut data, "qwen4exp");
    for (key, kind, bytes) in entries {
        string(&mut data, key);
        data.extend(kind.to_le_bytes());
        data.extend(bytes);
    }
    data.resize(data.len().div_ceil(32) * 32, 0);
    std::fs::write(path, data).unwrap();
}

fn profile_error(path: &std::path::Path) -> String {
    check_flash_next_profile(path).unwrap_err().to_string()
}

fn assert_missing_or_zero_fields_are_refused(path: &std::path::Path) {
    for index in 0..PROFILE_FIELDS.len() {
        let mut entries = good_profile();
        entries.remove(index);
        write_profile(path, entries);
        assert!(profile_error(path).contains(PROFILE_FIELDS[index].0));
        let mut entries = good_profile();
        entries[index].2 = 0u32.to_le_bytes().to_vec();
        write_profile(path, entries);
        assert!(check_flash_next_profile(path).is_err());
    }
}

fn assert_wrong_counts_and_kinds_are_refused(path: &std::path::Path) {
    for index in 0..4 {
        let mut entries = good_profile();
        entries[index].2 = (PROFILE_FIELDS[index].1 + 1).to_le_bytes().to_vec();
        write_profile(path, entries);
        assert!(profile_error(path).contains("expected"));
    }
    for (kind, bytes) in [
        (7, vec![1]),
        (6, 48f32.to_le_bytes().to_vec()),
        (5, (-1i32).to_le_bytes().to_vec()),
        (10, (1u64 << 32).to_le_bytes().to_vec()),
    ] {
        let mut entries = good_profile();
        entries[0] = (PROFILE_FIELDS[0].0, kind, bytes);
        write_profile(path, entries);
        assert!(profile_error(path).contains(PROFILE_FIELDS[0].0));
    }
}

fn assert_expert_counts_are_bounded(path: &std::path::Path) {
    let mut entries = good_profile();
    entries[4].2 = 256u32.to_le_bytes().to_vec();
    write_profile(path, entries);
    check_flash_next_profile(path).unwrap();
    let mut entries = good_profile();
    entries[5].2 = 513u32.to_le_bytes().to_vec();
    write_profile(path, entries);
    assert!(profile_error(path).contains("exceeds"));
}

fn assert_every_integer_width_is_admitted(path: &std::path::Path) {
    for kind in [0, 1, 2, 3, 4, 5, 10, 11] {
        let mut entries = good_profile();
        let bytes = 48u64.to_le_bytes();
        let n = match kind {
            0 | 1 => 1,
            2 | 3 => 2,
            4 | 5 => 4,
            _ => 8,
        };
        entries[0] = (PROFILE_FIELDS[0].0, kind, bytes[..n].to_vec());
        write_profile(path, entries);
        check_flash_next_profile(path).unwrap();
    }
}

/// A header of the Qwen4 shape: 41 blocks (40 of the trunk and the MTP block), its width, heads and expert counts, in
/// the order of `PROFILE_FIELDS`.
fn write_qwen4_profile(path: &std::path::Path) {
    let mut entries = good_profile();
    for (entry, value) in entries.iter_mut().zip([41u32, 2048, 16, 2, 256, 8]) {
        entry.2 = value.to_le_bytes().to_vec();
    }
    write_profile(path, entries);
}

#[test]
fn a_shape_whose_kernel_set_is_not_ready_is_refused_from_the_header() {
    let path = std::env::temp_dir().join(format!("leleka-gguf-kernels-{}", std::process::id()));
    write_qwen4_profile(&path);
    let blocked = |set: &KernelSet| KernelSet { blocker: Some("no device has run it"), ..*set }.refusal();
    let reason = refusal_of_declared_set(&path, blocked).unwrap();
    assert_eq!(reason, "kernel set qwen4-35b cannot serve yet: no device has run it");
    let uncompiled = |set: &KernelSet| KernelSet { compiled_for: &[], ..*set }.refusal();
    let reason = refusal_of_declared_set(&path, uncompiled).unwrap();
    assert_eq!(reason, "kernel set qwen4-35b has no compiled kernels in this build");
    std::fs::remove_file(&path).unwrap();
    assert_eq!(refusal_of_declared_set(&path, blocked), None);
}

#[test]
fn both_shipped_kernel_sets_are_admitted_from_the_header() {
    let path = std::env::temp_dir().join(format!("leleka-gguf-admitted-{}", std::process::id()));
    write_profile(&path, good_profile());
    assert_eq!(header_kernel_set(&path).unwrap().id, "flash-next");
    assert_eq!(kernel_set_refusal(&path), None);
    write_qwen4_profile(&path);
    assert_eq!(header_kernel_set(&path).unwrap().id, "qwen4-35b");
    assert_eq!(kernel_set_refusal(&path), None);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn admits_flash_metadata_and_rejects_incompatible_profiles() {
    let path = std::env::temp_dir().join(format!("leleka-gguf-profile-{}", std::process::id()));
    write_profile(&path, good_profile());
    check_flash_next_profile(&path).unwrap();
    assert_missing_or_zero_fields_are_refused(&path);
    assert_wrong_counts_and_kinds_are_refused(&path);
    assert_expert_counts_are_bounded(&path);
    assert_every_integer_width_is_admitted(&path);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn inspects_header_and_rejects_truncated_payload() {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    gguf.extend_from_slice(&1u64.to_le_bytes());
    string(&mut gguf, "general.architecture");
    gguf.extend_from_slice(&8u32.to_le_bytes());
    string(&mut gguf, "qwen4exp");
    string(&mut gguf, "test.weight");
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&4u64.to_le_bytes());
    gguf.extend_from_slice(&0u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    gguf.resize(128, 0);
    gguf.extend_from_slice(&[0; 16]);
    let path = std::env::temp_dir().join(format!("leleka-gguf-test-{}", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    let summary = inspect(&path).unwrap();
    assert_eq!(summary.tensors, 1);
    assert_eq!(summary.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(summary.types.get(&0), Some(&1));
    std::fs::write(&path, &gguf[..80]).unwrap();
    assert!(inspect(&path).is_err());
    std::fs::remove_file(path).unwrap();
}

/// A two-tensor GGUF image and the positions of the fields the layout tests corrupt.
struct IndexImage {
    gguf: Vec<u8>,
    shape_at: usize,
    kind_at: usize,
    offset_at: usize,
    data_start: usize,
}

fn index_image() -> IndexImage {
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&3u32.to_le_bytes());
    gguf.extend_from_slice(&2u64.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    string(&mut gguf, "norm");
    gguf.extend_from_slice(&1u32.to_le_bytes());
    gguf.extend_from_slice(&4u64.to_le_bytes());
    gguf.extend_from_slice(&0u32.to_le_bytes());
    gguf.extend_from_slice(&0u64.to_le_bytes());
    string(&mut gguf, "expert");
    gguf.extend_from_slice(&1u32.to_le_bytes());
    let shape_at = gguf.len();
    gguf.extend_from_slice(&256u64.to_le_bytes());
    let kind_at = gguf.len();
    gguf.extend_from_slice(&21u32.to_le_bytes());
    let offset_at = gguf.len();
    gguf.extend_from_slice(&32u64.to_le_bytes());
    let data_start = gguf.len().div_ceil(32) * 32;
    gguf.resize(data_start, 0);
    gguf.extend_from_slice(&[0u8; 16]);
    gguf.extend_from_slice(&[0u8; 16]);
    gguf.extend_from_slice(&[0u8; 110]);
    IndexImage { gguf, shape_at, kind_at, offset_at, data_start }
}

fn assert_exact_mixed_spans(path: &std::path::Path, data_start: usize) {
    let index = tensor_index(path).unwrap();
    assert_eq!(index.summary.data_start, data_start as u64);
    assert_eq!(index.tensors[0].bytes, 16);
    assert_eq!(index.tensors[1].offset, 32);
    assert_eq!(index.tensors[1].bytes, 110);
    let expected: [u8; 32] = Sha256::digest([0u8; 110]).into();
    assert_eq!(tensor_sha256(path, &index, 1).unwrap(), expected);
}

fn assert_bad_layouts_are_refused(path: &std::path::Path, image: &mut IndexImage) {
    let (shape_at, kind_at, offset_at) = (image.shape_at, image.kind_at, image.offset_at);
    let gguf = &mut image.gguf;
    gguf[offset_at..offset_at + 8].copy_from_slice(&0u64.to_le_bytes());
    std::fs::write(path, &*gguf).unwrap();
    assert!(tensor_index(path).is_err());
    gguf[offset_at..offset_at + 8].copy_from_slice(&32u64.to_le_bytes());
    gguf[shape_at..shape_at + 8].copy_from_slice(&255u64.to_le_bytes());
    std::fs::write(path, &*gguf).unwrap();
    assert!(tensor_index(path).is_err());
    gguf[shape_at..shape_at + 8].copy_from_slice(&256u64.to_le_bytes());
    gguf[kind_at..kind_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    std::fs::write(path, &*gguf).unwrap();
    assert!(tensor_index(path).is_err());
}

#[test]
fn indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts() {
    let mut image = index_image();
    let path = std::env::temp_dir().join(format!("leleka-gguf-index-{}", std::process::id()));
    std::fs::write(&path, &image.gguf).unwrap();
    assert_exact_mixed_spans(&path, image.data_start);

    assert_bad_layouts_are_refused(&path, &mut image);
    std::fs::remove_file(path).unwrap();
}

fn assert_whole_tensor_streams_in_bounded_chunks(source: &mut VerifiedGgufFile, fixture: &OwnedFixture) {
    let mut seen = 0;
    let mut callbacks = 0;
    source
        .stream_tensor(1, 0, fixture.large.len() as u64, |chunk| {
            assert!(!chunk.is_empty() && chunk.len() <= STREAM_BUFFER_BYTES);
            assert_eq!(chunk, &fixture.large[seen..seen + chunk.len()]);
            seen += chunk.len();
            callbacks += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, fixture.large.len());
    assert_eq!(callbacks, 4);
}

fn assert_partial_tensor_streams_exact_bytes(source: &mut VerifiedGgufFile, fixture: &OwnedFixture) {
    let mut partial = Vec::new();
    source
        .stream_tensor(1, 7, 13, |chunk| {
            partial.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(partial, fixture.large[7..20]);
}

#[test]
fn owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    assert_eq!(source.artifact_sha256(), <[u8; 32]>::from(Sha256::digest(&fixture.bytes)));
    assert_eq!(source.index().tensors.len(), 2);
    assert_eq!(source.index().tensors[1].bytes, fixture.large.len() as u64);
    for (number, expected) in [(0, &fixture.small), (1, &fixture.large)] {
        assert_eq!(source.tensor_sha256(number).unwrap(), <[u8; 32]>::from(Sha256::digest(expected)));
    }
    assert_whole_tensor_streams_in_bounded_chunks(&mut source, &fixture);
    assert_partial_tensor_streams_exact_bytes(&mut source, &fixture);
}

#[test]
fn owned_handle_rejects_bad_digest_nonregular_sources_and_tampering() {
    let fixture = OwnedFixture::new();
    for digest in
        ["", "abc", "sha256:abc", &format!("sha256:{}", "g".repeat(64)), &format!("SHA256:{}", "a".repeat(64))]
    {
        assert!(
            VerifiedGgufFile::open(&fixture.path, digest)
                .unwrap_err()
                .to_string()
                .contains("invalid GGUF artifact digest")
        );
    }
    assert!(
        VerifiedGgufFile::open(&fixture.directory, &fixture.digest()).unwrap_err().to_string().contains("regular file")
    );
    let mut tampered = fixture.bytes.clone();
    *tampered.last_mut().unwrap() ^= 1;
    std::fs::write(&fixture.path, tampered).unwrap();
    assert!(
        VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap_err().to_string().contains("SHA256 mismatch")
    );
}

#[test]
fn owned_handle_rejects_truncated_unsupported_and_bad_geometry_even_with_matching_digest() {
    let mut fixture = OwnedFixture::new();
    let original = fixture.bytes.clone();
    for fault in 0..4 {
        fixture.bytes = original.clone();
        match fault {
            0 => {
                fixture.bytes.pop();
            }
            1 => fixture.bytes[fixture.kind_at..fixture.kind_at + 4].copy_from_slice(&u32::MAX.to_le_bytes()),
            2 => fixture.bytes[fixture.offset_at..fixture.offset_at + 8].copy_from_slice(&0u64.to_le_bytes()),
            3 => fixture.bytes[4..8].copy_from_slice(&2u32.to_le_bytes()),
            _ => unreachable!(),
        }
        std::fs::write(&fixture.path, &fixture.bytes).unwrap();
        assert!(VerifiedGgufFile::open(&fixture.path, &fixture.digest()).is_err(), "fault {fault}");
    }
}
