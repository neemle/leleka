//! Tests of mod by topic (moved out of the test file by STRA-338): large_rows_chunk_by_stream_buffer_abort_immediately_then_recover_exact_cursor, sec_uc143_invalid_role_rank_row_expert_and_file_size_fail_before_callback, sec_uc143_checked_row_planner_refuses_alignment_product_tensor_and_file_overflow, sec_uc143_rank1_float_vectors_stream_literal_bytes_from_retained_fd ....

#[allow(unused_imports)]
use super::*;


#[test]
fn large_rows_chunk_by_stream_buffer_abort_immediately_then_recover_exact_cursor() {
    let (mut artifact, fixtures) = miniature();
    let role = TensorRole::Global(GlobalRole::Output);
    let mut sizes = Vec::new();
    let mut actual = Vec::new();
    // Production buffers 16 MiB, so a 128 KiB row arrives as one chunk.
    artifact
        .stream_row(role, 1, |chunk| {
            sizes.push(chunk.len());
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(sizes, [131072]);
    assert_eq!(actual, fixtures[0].payloads[14][131072..262144]);
    // Shrink the stream buffer to 64 KiB so each row spans two chunks.
    sizes.clear();
    actual.clear();
    crate::gguf::with_test_stream_buffer(65536, || {
        artifact
            .stream_row(role, 1, |chunk| {
                sizes.push(chunk.len());
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(sizes, [65536, 65536]);
    assert_eq!(actual, fixtures[0].payloads[14][131072..262144]);
    let mut callbacks = 0;
    let error = crate::gguf::with_test_stream_buffer(65536, || {
        artifact
            .stream_row(role, 0, |chunk| {
                callbacks += 1;
                assert_eq!(chunk, &fixtures[0].payloads[14][..65536]);
                Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "synthetic callback abort",
                ))
            })
            .unwrap_err()
    });
    assert_eq!(callbacks, 1);
    assert!(matches!(error, BindingError::Io(_)));
    assert_eq!(
        error.source().unwrap().to_string(),
        "synthetic callback abort"
    );
    let mut recovered = Vec::new();
    artifact
        .stream_row(role, 2, |chunk| {
            recovered.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(recovered, fixtures[0].payloads[14][262144..393216]);
}

#[test]
fn sec_uc143_invalid_role_rank_row_expert_and_file_size_fail_before_callback() {
    // [SEC][UC-143] malicious rank/index/size cannot deliver partial bytes.
    let (mut artifact, fixtures) = miniature();
    let plain = TensorRole::Global(GlobalRole::Output);
    let expert = TensorRole::Layer {
        layer: 0,
        role: LayerRole::FfnUpExperts,
    };
    let mut calls = 0;
    assert!(
        artifact
            .stream_row(plain, 3, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_row(expert, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(plain, 0, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(expert, 2, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_expert_row(expert, 0, u64::MAX, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert!(
        artifact
            .stream_row(
                TensorRole::Layer {
                    layer: 48,
                    role: LayerRole::SsmA
                },
                0,
                |_| {
                    calls += 1;
                    Ok(())
                }
            )
            .is_err()
    );
    assert_eq!(calls, 0);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixtures[0].path)
        .unwrap()
        .set_len(32)
        .unwrap();
    assert!(
        artifact
            .stream_row(plain, 0, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(calls, 0);
}

#[test]
fn sec_uc143_checked_row_planner_refuses_alignment_product_tensor_and_file_overflow() {
    // [SEC][UC-143] pure corrupted descriptor probes never require huge files.
    let (artifact, _fixtures) = miniature();
    let base = artifact.roles[&TensorRole::Global(GlobalRole::Output)].clone();
    for case in 0..11 {
        let mut tensor = base.clone();
        match case {
            0 => tensor.kind = u32::MAX,
            1 => {
                tensor.kind = 14;
                tensor.dimensions[0] = 255;
            }
            2 => tensor.dimensions[0] = 0,
            3 => {
                tensor.dimensions[0] = u64::MAX;
                tensor.dimensions[1] = 2;
            }
            4 => tensor.absolute_start = u64::MAX,
            5 => tensor.byte_length = 1,
            6 => tensor.file_size = 1,
            7 => tensor.dimensions = vec![32768],
            8 => tensor.byte_length -= 1,
            9 => tensor.dimensions[1] = u64::MAX,
            _ => tensor.byte_length += 1,
        };
        assert!(
            plan_row(&tensor, 0, None).is_err(),
            "malformed descriptor case{case}"
        );
    }
    let mut tensor = base;
    tensor.dimensions = vec![256, u64::MAX, 2];
    tensor.kind = 14;
    tensor.byte_length = u64::MAX;
    assert!(plan_row(&tensor, 0, Some(1)).is_err());
}

#[test]
fn sec_uc143_rank1_float_vectors_stream_literal_bytes_from_retained_fd() {
    // [SEC][UC-143] replacement filenames cannot substitute verified vectors.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, fixtures) = rank1_vector_owner(kind, expected);
        fixtures[0].replace_path();
        let mut actual = Vec::new();
        let mut callbacks = 0;
        artifact
            .stream_row(RANK1_ROLE, 0, |chunk| {
                callbacks += 1;
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        assert_eq!(callbacks, 1);
        assert_eq!(actual, expected, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_row_and_expert_before_callback() {
    // [SEC][UC-143] a vector is exactly one row and has no expert axis.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, _fixtures) = rank1_vector_owner(kind, expected);
        let mut callbacks = 0;
        for row in [1, u64::MAX] {
            let error = artifact
                .stream_row(RANK1_ROLE, row, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, BindingError::Range("row_index")));
        }
        for expert in [0, 1, u64::MAX] {
            let error = artifact
                .stream_expert_row(RANK1_ROLE, expert, 0, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(matches!(error, BindingError::Role("rank_mismatch")));
        }
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_kind_extent_and_bounds_before_callback() {
    // [SEC][UC-143] corrupted private descriptors cannot leak partial bytes.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, _fixtures) = rank1_vector_owner(kind, expected);
        let base = artifact.roles[&RANK1_ROLE].clone();
        let mut callbacks = 0;
        for case in 0..4 {
            let mut tensor = base.clone();
            match case {
                0 => {
                    tensor.kind = 14;
                    tensor.dimensions = vec![256];
                    tensor.byte_length = 210;
                }
                1 => tensor.byte_length += 1,
                2 => tensor.absolute_start = u64::MAX,
                _ => tensor.file_size = tensor.absolute_start + tensor.byte_length - 1,
            }
            artifact.roles.insert(RANK1_ROLE, tensor);
            let error = artifact
                .stream_row(RANK1_ROLE, 0, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(match case {
                0 => matches!(error, BindingError::Geometry("kind")),
                1 => matches!(error, BindingError::Geometry("indexed_byte_count")),
                _ => matches!(error, BindingError::Range("file_bounds")),
            });
        }
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_retained_file_truncation_before_callback() {
    // [SEC][UC-143] retained FD size is checked before delivering vector data.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, fixtures) = rank1_vector_owner(kind, expected);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixtures[0].path)
            .unwrap()
            .set_len(32)
            .unwrap();
        let mut callbacks = 0;
        let error = artifact
            .stream_row(RANK1_ROLE, 0, |_| {
                callbacks += 1;
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(error, BindingError::Io(_)));
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}
