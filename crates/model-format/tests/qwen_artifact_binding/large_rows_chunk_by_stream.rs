//! Tests of mod by topic (moved out of the test file by STRA-338):
//! large_rows_chunk_by_stream_buffer_abort_immediately_then_recover_exact_cursor,
//! sec_uc143_invalid_role_rank_row_expert_and_file_size_fail_before_callback,
//! sec_uc143_checked_row_planner_refuses_alignment_product_tensor_and_file_overflow,
//! sec_uc143_rank1_float_vectors_stream_literal_bytes_from_retained_fd ....

use super::{
    BindingError, Error, GlobalRole, LayerRole, Qwen4ExpArtifact, RANK1_ROLE, RANK1_VECTOR_BYTES, ResolvedTensor,
    TensorRole, io, miniature, plan_row, rank1_vector_owner,
};

/// The chunk sizes and the bytes `stream_row` delivers for one row.
fn collect_row(artifact: &mut Qwen4ExpArtifact, role: TensorRole, row: u64) -> (Vec<usize>, Vec<u8>) {
    let mut sizes = Vec::new();
    let mut actual = Vec::new();
    artifact
        .stream_row(role, row, |chunk| {
            sizes.push(chunk.len());
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    (sizes, actual)
}

fn assert_callback_abort_is_reported_after_one_chunk(
    artifact: &mut Qwen4ExpArtifact,
    role: TensorRole,
    payload: &[u8],
) {
    let mut callbacks = 0;
    let error = crate::gguf::with_test_stream_buffer(65536, || {
        artifact
            .stream_row(role, 0, |chunk| {
                callbacks += 1;
                assert_eq!(chunk, &payload[..65536]);
                Err(io::Error::new(io::ErrorKind::Interrupted, "synthetic callback abort"))
            })
            .unwrap_err()
    });
    assert_eq!(callbacks, 1);
    assert!(matches!(error, BindingError::Io(_)));
    assert_eq!(error.source().unwrap().to_string(), "synthetic callback abort");
}

#[test]
fn large_rows_chunk_by_stream_buffer_abort_immediately_then_recover_exact_cursor() {
    let (mut artifact, fixtures) = miniature();
    let role = TensorRole::Global(GlobalRole::Output);
    let payload = &fixtures[0].payloads[14];
    // Production buffers 16 MiB, so a 128 KiB row arrives as one chunk.
    let (sizes, actual) = collect_row(&mut artifact, role, 1);
    assert_eq!(sizes, [131072]);
    assert_eq!(actual, payload[131072..262144]);
    // Shrink the stream buffer to 64 KiB so each row spans two chunks.
    let (sizes, actual) = crate::gguf::with_test_stream_buffer(65536, || collect_row(&mut artifact, role, 1));
    assert_eq!(sizes, [65536, 65536]);
    assert_eq!(actual, payload[131072..262144]);
    assert_callback_abort_is_reported_after_one_chunk(&mut artifact, role, payload);
    let (_, recovered) = collect_row(&mut artifact, role, 2);
    assert_eq!(recovered, payload[262144..393216]);
}

fn assert_row_refused(artifact: &mut Qwen4ExpArtifact, role: TensorRole, row: u64, calls: &mut usize) {
    assert!(
        artifact
            .stream_row(role, row, |_| {
                *calls += 1;
                Ok(())
            })
            .is_err()
    );
}

fn assert_expert_row_refused(artifact: &mut Qwen4ExpArtifact, role: TensorRole, at: (u64, u64), calls: &mut usize) {
    assert!(
        artifact
            .stream_expert_row(role, at.0, at.1, |_| {
                *calls += 1;
                Ok(())
            })
            .is_err()
    );
}

#[test]
fn sec_uc143_invalid_role_rank_row_expert_and_file_size_fail_before_callback() {
    // [SEC][UC-143] malicious rank/index/size cannot deliver partial bytes.
    let (mut artifact, fixtures) = miniature();
    let plain = TensorRole::Global(GlobalRole::Output);
    let expert = TensorRole::Layer { layer: 0, role: LayerRole::FfnUpExperts };
    let mut calls = 0;
    assert_row_refused(&mut artifact, plain, 3, &mut calls);
    assert_row_refused(&mut artifact, expert, 0, &mut calls);
    assert_expert_row_refused(&mut artifact, plain, (0, 0), &mut calls);
    assert_expert_row_refused(&mut artifact, expert, (2, 0), &mut calls);
    assert_expert_row_refused(&mut artifact, expert, (0, u64::MAX), &mut calls);
    assert_row_refused(&mut artifact, TensorRole::Layer { layer: 48, role: LayerRole::SsmA }, 0, &mut calls);
    assert_eq!(calls, 0);
    std::fs::OpenOptions::new().write(true).open(&fixtures[0].path).unwrap().set_len(32).unwrap();
    assert_row_refused(&mut artifact, plain, 0, &mut calls);
    assert_eq!(calls, 0);
}

/// Corruptions of the output tensor's descriptor, each of which the row planner must refuse.
const DESCRIPTOR_CORRUPTIONS: [fn(&mut ResolvedTensor); 11] = [
    |t| t.kind = u32::MAX,
    |t| {
        t.kind = 14;
        t.dimensions[0] = 255;
    },
    |t| t.dimensions[0] = 0,
    |t| {
        t.dimensions[0] = u64::MAX;
        t.dimensions[1] = 2;
    },
    |t| t.absolute_start = u64::MAX,
    |t| t.byte_length = 1,
    |t| t.file_size = 1,
    |t| t.dimensions = vec![32768],
    |t| t.byte_length -= 1,
    |t| t.dimensions[1] = u64::MAX,
    |t| t.byte_length += 1,
];

#[test]
fn sec_uc143_checked_row_planner_refuses_alignment_product_tensor_and_file_overflow() {
    // [SEC][UC-143] pure corrupted descriptor probes never require huge files.
    let (artifact, _fixtures) = miniature();
    let base = artifact.roles[&TensorRole::Global(GlobalRole::Output)].clone();
    for (case, corrupt) in DESCRIPTOR_CORRUPTIONS.iter().enumerate() {
        let mut tensor = base.clone();
        corrupt(&mut tensor);
        assert!(plan_row(&tensor, 0, None).is_err(), "malformed descriptor case{case}");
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

fn corrupted_vector_descriptor(base: &ResolvedTensor, case: u32) -> ResolvedTensor {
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
    tensor
}

fn assert_vector_descriptor_error(case: u32, error: &BindingError) {
    assert!(match case {
        0 => matches!(error, BindingError::Geometry("kind")),
        1 => matches!(error, BindingError::Geometry("indexed_byte_count")),
        _ => matches!(error, BindingError::Range("file_bounds")),
    });
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_kind_extent_and_bounds_before_callback() {
    // [SEC][UC-143] corrupted private descriptors cannot leak partial bytes.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, _fixtures) = rank1_vector_owner(kind, expected);
        let base = artifact.roles[&RANK1_ROLE].clone();
        let mut callbacks = 0;
        for case in 0..4 {
            artifact.roles.insert(RANK1_ROLE, corrupted_vector_descriptor(&base, case));
            let error = artifact
                .stream_row(RANK1_ROLE, 0, |_| {
                    callbacks += 1;
                    Ok(())
                })
                .unwrap_err();
            assert_vector_descriptor_error(case, &error);
        }
        assert_eq!(callbacks, 0, "rank1 kind {kind}");
    }
}

#[test]
fn sec_uc143_rank1_float_vectors_refuse_retained_file_truncation_before_callback() {
    // [SEC][UC-143] retained FD size is checked before delivering vector data.
    for (kind, expected) in RANK1_VECTOR_BYTES {
        let (mut artifact, fixtures) = rank1_vector_owner(kind, expected);
        std::fs::OpenOptions::new().write(true).open(&fixtures[0].path).unwrap().set_len(32).unwrap();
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
