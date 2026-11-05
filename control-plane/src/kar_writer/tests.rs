//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn streams_canonical_nested_section_and_rejects_corruption() {
    let source = SourceIdentity {
        name: "nested-fixture",
        architecture: "qwen35",
        builder: "strata-next-test",
        digest: Sha256::digest(b"source").into(),
        total_elements: 32,
        bytes: 6,
    };
    let book1 = [0xbc00, 0x3c00];
    let book2 = [0xbe00, 0xb800, 0x3800, 0x3e00];
    let books: [&[u16]; 2] = [&book1, &book2];
    let plane1 = [0xaaaa_aaaa];
    let plane2 = [0x5555_5555];
    let planes: [&[u32]; 2] = [&plane1, &plane2];
    let source_digest: [u8; 32] = Sha256::digest(b"weights").into();
    let original =
        std::env::temp_dir().join(format!("strata-nested-{}.kar", std::process::id()));
    let streamed =
        std::env::temp_dir().join(format!("strata-nested-stream-{}.kar", std::process::id()));
    let spool =
        std::env::temp_dir().join(format!("strata-nested-spool-{}.bin", std::process::id()));
    let _ = fs::remove_file(&original);
    let _ = fs::remove_file(&streamed);
    let nested = [Tensor {
        name: "expert",
        dims: &[32],
        source_dtype: 1,
        source_digest,
        source_offset: 0,
        data: TensorData::Nested {
            group: 32,
            nesting: 0,
            planes_min: 1,
            planes_max: 2,
            scales: &[0x3c00],
            books: &books,
            planes: &planes,
        },
    }];
    write_archive(&original, &source, &nested).unwrap();
    let reference = fs::read(&original).unwrap();
    let section_offset =
        u64::from_le_bytes(reference[256 + 112..256 + 120].try_into().unwrap()) as usize;
    let section_bytes =
        u64::from_le_bytes(reference[256 + 120..256 + 128].try_into().unwrap()) as usize;
    let section = &reference[section_offset..section_offset + section_bytes];
    let native_spool = std::env::temp_dir().join(format!(
        "strata-nested-native-spool-{}.bin",
        std::process::id()
    ));
    let _ = fs::remove_file(&native_spool);
    let native_section = write_nested_section(&native_spool, &nested[0]).unwrap();
    assert_eq!(native_section.bytes, section_bytes as u64);
    assert_eq!(fs::read(&native_spool).unwrap(), section);
    let expected_digest: [u8; 32] = Sha256::digest(section).into();
    assert_eq!(native_section.digest, expected_digest);
    let mut spool_bytes = vec![0xabu8; 11];
    spool_bytes.extend_from_slice(section);
    fs::write(&spool, &spool_bytes).unwrap();
    let digest: [u8; 32] = Sha256::digest(section).into();
    let file_tensor = |digest| {
        [Tensor {
            name: "expert",
            dims: &[32],
            source_dtype: 1,
            source_digest,
            source_offset: 0,
            data: TensorData::NestedFile {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: 2,
                levels: 2,
                path: &spool,
                offset: 11,
                bytes: section_bytes as u64,
                digest,
            },
        }]
    };
    write_archive(&streamed, &source, &file_tensor(digest)).unwrap();
    assert_eq!(fs::read(&streamed).unwrap(), reference);
    fs::remove_file(&streamed).unwrap();

    spool_bytes[11] = 0;
    spool_bytes[12] = 0x7c;
    fs::write(&spool, &spool_bytes).unwrap();
    assert!(
        write_archive(&streamed, &source, &file_tensor(digest))
            .unwrap_err()
            .contains("non-finite f16 scale")
    );
    assert!(!streamed.exists());
    spool_bytes[11..11 + section_bytes].copy_from_slice(section);
    spool_bytes[13] = 1;
    fs::write(&spool, &spool_bytes).unwrap();
    assert!(
        write_archive(&streamed, &source, &file_tensor(digest))
            .unwrap_err()
            .contains("nonzero padding")
    );
    assert!(!streamed.exists());
    spool_bytes[11..11 + section_bytes].copy_from_slice(section);
    fs::write(&spool, &spool_bytes).unwrap();
    assert!(
        write_archive(&streamed, &source, &file_tensor([0; 32]))
            .unwrap_err()
            .contains("nested section digest mismatch")
    );
    assert!(!streamed.exists());
    fs::remove_file(original).unwrap();
    fs::remove_file(spool).unwrap();
    fs::remove_file(native_spool).unwrap();
}

#[test]
fn streams_raw_tensor_across_buffer_boundary() {
    let raw = vec![0x5au8; 1_048_580];
    let source = SourceIdentity {
        name: "large-synthetic",
        architecture: "qwen35",
        builder: "strata-next-test",
        digest: Sha256::digest(&raw).into(),
        total_elements: 262_145,
        bytes: raw.len() as u64,
    };
    let input =
        std::env::temp_dir().join(format!("strata-kar-large-{}.bin", std::process::id()));
    let output =
        std::env::temp_dir().join(format!("strata-kar-large-{}.kar", std::process::id()));
    let _ = fs::remove_file(&output);
    fs::write(&input, &raw).unwrap();
    let tensors = [Tensor {
        name: "large",
        dims: &[262_145],
        source_dtype: 0,
        source_digest: Sha256::digest(&raw).into(),
        source_offset: 0,
        data: TensorData::RawFile {
            path: &input,
            offset: 0,
            bytes: raw.len() as u64,
        },
    }];
    let summary = write_archive(&output, &source, &tensors).unwrap();
    assert_eq!(summary.tensor_count, 1);
    assert_eq!(summary.total_elements, 262_145);
    assert_eq!(kar::verify(&output).unwrap(), summary);
    fs::remove_file(output).unwrap();
    fs::remove_file(input).unwrap();
}

#[test]
fn consuming_writer_removes_staged_input_after_verified_copy() {
    let raw = (0..32u32)
        .flat_map(|value| (value as f32).to_le_bytes())
        .collect::<Vec<_>>();
    let root = std::env::temp_dir().join(format!("strata-kar-consume-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let input = root.join("section.bin");
    let output = root.join("archive.kar");
    fs::write(&input, &raw).unwrap();
    let digest: [u8; 32] = Sha256::digest(&raw).into();
    let source = SourceIdentity {
        name: "synthetic",
        architecture: "qwen35",
        builder: "consume-test",
        digest,
        total_elements: 32,
        bytes: raw.len() as u64,
    };
    let tensors = [Tensor {
        name: "raw",
        dims: &[32],
        source_dtype: 0,
        source_digest: digest,
        source_offset: 0,
        data: TensorData::RawFile {
            path: &input,
            offset: 0,
            bytes: raw.len() as u64,
        },
    }];
    let summary = write_archive_consuming_files(&output, &source, &tensors).unwrap();
    assert!(!input.exists());
    assert_eq!(kar::verify(&output).unwrap(), summary);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn archive_bytes_match_pinned_koference_reference_writer() {
    // Oracle: koference 806d2398, r08/code/kar_container.py, RAW + NESTED fixture.
    let raw = (0..32)
        .flat_map(|value| (value as f32).to_le_bytes())
        .collect::<Vec<_>>();
    let mut source_bytes = raw.clone();
    source_bytes.extend_from_slice(b"weights");
    let source = SourceIdentity {
        name: "synthetic",
        architecture: "qwen35",
        builder: "kar_container.py/2",
        digest: Sha256::digest(&source_bytes).into(),
        total_elements: 64,
        bytes: source_bytes.len() as u64,
    };
    let book1 = [0xbc00, 0x3c00];
    let book2 = [0xbe00, 0xb800, 0x3800, 0x3e00];
    let books: [&[u16]; 2] = [&book1, &book2];
    let plane1 = [0xaaaa_aaaa];
    let plane2 = [0x5555_5555];
    let planes: [&[u32]; 2] = [&plane1, &plane2];
    let tensors = [
        Tensor {
            name: "norm",
            dims: &[32],
            source_dtype: 0,
            source_digest: Sha256::digest(&raw).into(),
            source_offset: 0,
            data: TensorData::Raw(&raw),
        },
        Tensor {
            name: "expert",
            dims: &[32],
            source_dtype: 1,
            source_digest: Sha256::digest(b"weights").into(),
            source_offset: 0,
            data: TensorData::Nested {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: 2,
                scales: &[0x3c00],
                books: &books,
                planes: &planes,
            },
        },
    ];
    let path =
        std::env::temp_dir().join(format!("strata-kar-writer-{}.kar", std::process::id()));
    let _ = fs::remove_file(&path);
    let summary = write_archive(&path, &source, &tensors).unwrap();
    assert_eq!(summary.archive_bytes, 1280);
    assert_eq!(summary.tensor_count, 2);
    assert_eq!(summary.accounted_bpw, 160.0);
    let archive = fs::read(&path).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&archive)),
        "013d3daa3f8ee70feb7045eee29390cb51e16d2a8558444cc8d6cbb91918f4f2"
    );
    assert!(write_archive(&path, &source, &tensors).is_err());
    let other = path.with_file_name(format!("strata-kar-stale-{}.kar", std::process::id()));
    let stale = other.with_file_name(format!(
        "{}.part",
        other.file_name().unwrap().to_string_lossy()
    ));
    fs::write(&stale, b"previous work").unwrap();
    assert!(write_archive(&other, &source, &tensors).is_err());
    assert_eq!(fs::read(&stale).unwrap(), b"previous work");
    fs::remove_file(stale).unwrap();
    let invalid = [Tensor {
        name: "bad-scale",
        dims: &[32],
        source_dtype: 1,
        source_digest: Sha256::digest(b"weights").into(),
        source_offset: 0,
        data: TensorData::Nested {
            group: 32,
            nesting: 0,
            planes_min: 1,
            planes_max: 2,
            scales: &[0x7c00],
            books: &books,
            planes: &planes,
        },
    }];
    assert!(
        write_archive(&other, &source, &invalid)
            .unwrap_err()
            .contains("non-finite f16 scale")
    );
    assert!(!other.exists());
    let raw_file =
        path.with_file_name(format!("strata-kar-raw-input-{}.bin", std::process::id()));
    let mut padded_raw = vec![0u8; 17];
    padded_raw.extend_from_slice(&raw);
    fs::write(&raw_file, &padded_raw).unwrap();
    let streamed_tensors = [
        Tensor {
            name: "norm",
            dims: &[32],
            source_dtype: 0,
            source_digest: Sha256::digest(&raw).into(),
            source_offset: 0,
            data: TensorData::RawFile {
                path: &raw_file,
                offset: 17,
                bytes: raw.len() as u64,
            },
        },
        Tensor {
            name: "expert",
            dims: &[32],
            source_dtype: 1,
            source_digest: Sha256::digest(b"weights").into(),
            source_offset: 0,
            data: TensorData::Nested {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: 2,
                scales: &[0x3c00],
                books: &books,
                planes: &planes,
            },
        },
    ];
    let streamed =
        path.with_file_name(format!("strata-kar-streamed-{}.kar", std::process::id()));
    let _ = fs::remove_file(&streamed);
    write_archive(&streamed, &source, &streamed_tensors).unwrap();
    assert_eq!(fs::read(&streamed).unwrap(), archive);
    padded_raw[17] ^= 1;
    fs::write(&raw_file, padded_raw).unwrap();
    let corrupt = path.with_file_name(format!("strata-kar-corrupt-{}.kar", std::process::id()));
    let _ = fs::remove_file(&corrupt);
    assert!(
        write_archive(&corrupt, &source, &streamed_tensors)
            .unwrap_err()
            .contains("RAW source digest mismatch")
    );
    assert!(!corrupt.exists());
    fs::remove_file(streamed).unwrap();
    fs::remove_file(raw_file).unwrap();
    fs::remove_file(path).unwrap();
}
