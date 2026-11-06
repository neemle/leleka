//! Tests of tests by topic (moved out of the test file by STRA-338): admits_flash_metadata_and_rejects_incompatible_profiles, inspects_header_and_rejects_truncated_payload, indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts, owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks ....

#[allow(unused_imports)]
use super::*;


#[test]
fn admits_flash_metadata_and_rejects_incompatible_profiles() {
    let path = std::env::temp_dir().join(format!("strata-gguf-profile-{}", std::process::id()));
    let fields = [
        ("qwen4exp.block_count", 48u32),
        ("qwen4exp.embedding_length", 2560),
        ("qwen4exp.attention.head_count", 24),
        ("qwen4exp.attention.head_count_kv", 2),
        ("qwen4exp.expert_count", 512),
        ("qwen4exp.expert_used_count", 10),
    ];
    let write = |entries: Vec<(&str, u32, Vec<u8>)>| {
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
        std::fs::write(&path, data).unwrap();
    };
    let good = || {
        fields
            .iter()
            .map(|(k, v)| (*k, 4, v.to_le_bytes().to_vec()))
            .collect::<Vec<_>>()
    };
    write(good());
    check_flash_next_profile(&path).unwrap();
    for index in 0..fields.len() {
        let mut entries = good();
        entries.remove(index);
        write(entries);
        assert!(
            check_flash_next_profile(&path)
                .unwrap_err()
                .to_string()
                .contains(fields[index].0)
        );
        let mut entries = good();
        entries[index].2 = 0u32.to_le_bytes().to_vec();
        write(entries);
        assert!(check_flash_next_profile(&path).is_err());
    }
    for index in 0..4 {
        let mut entries = good();
        entries[index].2 = (fields[index].1 + 1).to_le_bytes().to_vec();
        write(entries);
        assert!(
            check_flash_next_profile(&path)
                .unwrap_err()
                .to_string()
                .contains("expected")
        );
    }
    for (kind, bytes) in [
        (7, vec![1]),
        (6, 48f32.to_le_bytes().to_vec()),
        (5, (-1i32).to_le_bytes().to_vec()),
        (10, (1u64 << 32).to_le_bytes().to_vec()),
    ] {
        let mut entries = good();
        entries[0] = (fields[0].0, kind, bytes);
        write(entries);
        assert!(
            check_flash_next_profile(&path)
                .unwrap_err()
                .to_string()
                .contains(fields[0].0)
        );
    }
    let mut entries = good();
    entries[4].2 = 256u32.to_le_bytes().to_vec();
    write(entries);
    check_flash_next_profile(&path).unwrap();
    let mut entries = good();
    entries[5].2 = 513u32.to_le_bytes().to_vec();
    write(entries);
    assert!(
        check_flash_next_profile(&path)
            .unwrap_err()
            .to_string()
            .contains("exceeds")
    );
    for kind in [0, 1, 2, 3, 4, 5, 10, 11] {
        let mut entries = good();
        let bytes = 48u64.to_le_bytes();
        let n = match kind {
            0 | 1 => 1,
            2 | 3 => 2,
            4 | 5 => 4,
            _ => 8,
        };
        entries[0] = (fields[0].0, kind, bytes[..n].to_vec());
        write(entries);
        check_flash_next_profile(&path).unwrap();
    }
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
    let path = std::env::temp_dir().join(format!("strata-gguf-test-{}", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    let summary = inspect(&path).unwrap();
    assert_eq!(summary.tensors, 1);
    assert_eq!(summary.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(summary.types.get(&0), Some(&1));
    std::fs::write(&path, &gguf[..80]).unwrap();
    assert!(inspect(&path).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn indexes_exact_mixed_tensor_spans_and_rejects_bad_layouts() {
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
    let path = std::env::temp_dir().join(format!("strata-gguf-index-{}", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    let index = tensor_index(&path).unwrap();
    assert_eq!(index.summary.data_start, data_start as u64);
    assert_eq!(index.tensors[0].bytes, 16);
    assert_eq!(index.tensors[1].offset, 32);
    assert_eq!(index.tensors[1].bytes, 110);
    let expected: [u8; 32] = Sha256::digest([0u8; 110]).into();
    assert_eq!(tensor_sha256(&path, &index, 1).unwrap(), expected);

    gguf[offset_at..offset_at + 8].copy_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, &gguf).unwrap();
    assert!(tensor_index(&path).is_err());
    gguf[offset_at..offset_at + 8].copy_from_slice(&32u64.to_le_bytes());
    gguf[shape_at..shape_at + 8].copy_from_slice(&255u64.to_le_bytes());
    std::fs::write(&path, &gguf).unwrap();
    assert!(tensor_index(&path).is_err());
    gguf[shape_at..shape_at + 8].copy_from_slice(&256u64.to_le_bytes());
    gguf[kind_at..kind_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    std::fs::write(&path, &gguf).unwrap();
    assert!(tensor_index(&path).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn owned_handle_verifies_artifact_and_streams_exact_tensor_bytes_with_bounded_chunks() {
    let fixture = OwnedFixture::new();
    let mut source = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    assert_eq!(
        source.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&fixture.bytes))
    );
    assert_eq!(source.index().tensors.len(), 2);
    assert_eq!(source.index().tensors[1].bytes, fixture.large.len() as u64);
    for (number, expected) in [(0, &fixture.small), (1, &fixture.large)] {
        assert_eq!(
            source.tensor_sha256(number).unwrap(),
            <[u8; 32]>::from(Sha256::digest(expected))
        );
    }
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
fn owned_handle_rejects_bad_digest_nonregular_sources_and_tampering() {
    let fixture = OwnedFixture::new();
    for digest in [
        "",
        "abc",
        "sha256:abc",
        &format!("sha256:{}", "g".repeat(64)),
        &format!("SHA256:{}", "a".repeat(64)),
    ] {
        assert!(
            VerifiedGgufFile::open(&fixture.path, digest)
                .unwrap_err()
                .to_string()
                .contains("invalid GGUF artifact digest")
        );
    }
    assert!(
        VerifiedGgufFile::open(&fixture.directory, &fixture.digest())
            .unwrap_err()
            .to_string()
            .contains("regular file")
    );
    let mut tampered = fixture.bytes.clone();
    *tampered.last_mut().unwrap() ^= 1;
    std::fs::write(&fixture.path, tampered).unwrap();
    assert!(
        VerifiedGgufFile::open(&fixture.path, &fixture.digest())
            .unwrap_err()
            .to_string()
            .contains("SHA256 mismatch")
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
            1 => fixture.bytes[fixture.kind_at..fixture.kind_at + 4]
                .copy_from_slice(&u32::MAX.to_le_bytes()),
            2 => fixture.bytes[fixture.offset_at..fixture.offset_at + 8]
                .copy_from_slice(&0u64.to_le_bytes()),
            3 => fixture.bytes[4..8].copy_from_slice(&2u32.to_le_bytes()),
            _ => unreachable!(),
        }
        std::fs::write(&fixture.path, &fixture.bytes).unwrap();
        assert!(
            VerifiedGgufFile::open(&fixture.path, &fixture.digest()).is_err(),
            "fault {fault}"
        );
    }
}
