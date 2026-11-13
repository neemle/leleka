//! Tests of mod by topic (moved out of the test file by STRA-338):
//! matrix_and_secondary_spans_equal_literal_and_legacy_rows_for_all_encoded_kinds,
//! every_expert_first_tail_and_last_span_stays_in_its_own_encoded_plane,
//! retained_fd_and_chunked_streams_preserve_large_tiles_after_both_paths_are_replaced,
//! invalid_count_rank_indices_and_cross_expert_spans_never_invoke_consumer ....

use super::{
    BindingError, EXPERT, Error, FORMATS, LARGE, LayerRole, PLE, Qwen4ExpArtifact, ROWS, ResolvedTensor, RowRange,
    SPANS, TensorRole, VECTOR, io, literal_bytes, matrix, rows, tiny_tiles, with_test_stream_buffer,
};

/// The rows one at a time through `stream_row`, concatenated: what the legacy reader delivered.
fn legacy_rows(artifact: &mut Qwen4ExpArtifact, role: TensorRole, first: u64, count: u64) -> Vec<u8> {
    let mut old = Vec::new();
    for row in first..first + count {
        artifact
            .stream_row(role, row, |chunk| {
                old.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
    }
    old
}

/// The chunk sizes and the bytes `stream_rows` delivers for a span.
fn collect_tiles(artifact: &mut Qwen4ExpArtifact, role: TensorRole, first: u64, count: u64) -> (Vec<usize>, Vec<u8>) {
    let mut sizes = Vec::new();
    let mut actual = Vec::new();
    artifact
        .stream_rows(role, first, count, |chunk| {
            sizes.push(chunk.len());
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    (sizes, actual)
}

fn assert_matrix_spans_equal_literal_and_legacy_rows(artifact: &mut Qwen4ExpArtifact) {
    for (number, &(_, width)) in FORMATS.iter().enumerate() {
        for (first, count) in SPANS {
            let actual = rows(artifact, matrix(number), first, count);
            let old = legacy_rows(artifact, matrix(number), first, count);
            assert_eq!(actual, old, "kind {}, span {first}+{count}", FORMATS[number].0);
            assert_eq!(actual, literal_bytes(first * width, count * width, number as u64, 0));
        }
    }
}

fn assert_secondary_ple_spans_equal_literal_and_legacy_rows(artifact: &mut Qwen4ExpArtifact) {
    for (first, count) in SPANS {
        let actual = rows(artifact, PLE, first, count);
        let old = legacy_rows(artifact, PLE, first, count);
        assert_eq!(actual, old);
        assert_eq!(actual, literal_bytes(first * 90, count * 90, 0, 1));
    }
}

#[test]
fn matrix_and_secondary_spans_equal_literal_and_legacy_rows_for_all_encoded_kinds() {
    let (mut artifact, _owners) = tiny_tiles();
    assert_matrix_spans_equal_literal_and_legacy_rows(&mut artifact);
    assert_secondary_ple_spans_equal_literal_and_legacy_rows(&mut artifact);
    let old = legacy_rows(&mut artifact, VECTOR, 0, 1);
    assert_eq!(rows(&mut artifact, VECTOR, 0, 1), old);
    assert_eq!(old, literal_bytes(0, 1024, 15, 0));
}

#[test]
fn every_expert_first_tail_and_last_span_stays_in_its_own_encoded_plane() {
    let (mut artifact, _owners) = tiny_tiles();
    for expert in 0..3 {
        for (first, count) in SPANS {
            let mut actual = Vec::new();
            artifact
                .stream_expert_rows(EXPERT, expert, RowRange { first, count }, |chunk| {
                    assert!(!chunk.is_empty() && chunk.len() <= 65536);
                    actual.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            let mut old = Vec::new();
            for row in first..first + count {
                artifact
                    .stream_expert_row(EXPERT, expert, row, |chunk| {
                        old.extend_from_slice(chunk);
                        Ok(())
                    })
                    .unwrap();
            }
            assert_eq!(actual, old);
            assert_eq!(actual, literal_bytes((expert * ROWS + first) * 210, count * 210, 14, 0));
        }
    }
}

#[test]
fn retained_fd_and_chunked_streams_preserve_large_tiles_after_both_paths_are_replaced() {
    let (mut artifact, owners) = tiny_tiles();
    for owner in &owners {
        owner.replace_path();
    }
    // Production buffers 16 MiB, so this 128 KiB tile arrives as one chunk.
    let (sizes, actual) = collect_tiles(&mut artifact, LARGE, 0, 64);
    assert_eq!(sizes, [131072]);
    assert_eq!(actual, literal_bytes(0, 131072, 13, 0));
    // Same retained descriptor with the stream buffer shrunk to 64 KiB.
    let (sizes, actual) = with_test_stream_buffer(65536, || collect_tiles(&mut artifact, LARGE, 0, 64));
    assert_eq!(sizes, [65536, 65536]);
    assert_eq!(actual, literal_bytes(0, 131072, 13, 0));
    assert_eq!(rows(&mut artifact, LARGE, 64, 6), literal_bytes(131072, 12288, 13, 0));
    assert_eq!(rows(&mut artifact, PLE, 63, 7), literal_bytes(5670, 630, 0, 1));
}

fn assert_rows_refused(artifact: &mut Qwen4ExpArtifact, role: TensorRole, span: (u64, u64), calls: &mut usize) {
    assert!(
        artifact
            .stream_rows(role, span.0, span.1, |_| {
                *calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(*calls, 0);
}

fn assert_expert_rows_refused(
    artifact: &mut Qwen4ExpArtifact,
    role: TensorRole,
    expert: u64,
    span: (u64, u64),
    calls: &mut usize,
) {
    assert!(
        artifact
            .stream_expert_rows(role, expert, RowRange { first: span.0, count: span.1 }, |_| {
                *calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(*calls, 0);
}

#[test]
fn invalid_count_rank_indices_and_cross_expert_spans_never_invoke_consumer() {
    let (mut artifact, _owners) = tiny_tiles();
    let mut calls = 0;
    assert_invalid_row_spans_refused(&mut artifact, &mut calls);
    assert_invalid_expert_spans_refused(&mut artifact, &mut calls);
}

fn assert_invalid_row_spans_refused(artifact: &mut Qwen4ExpArtifact, calls: &mut usize) {
    for (role, first, count) in [
        (LARGE, 0, 0),
        (LARGE, 0, 65),
        (LARGE, 69, 2),
        (LARGE, 70, 1),
        (LARGE, u64::MAX, 1),
        (LARGE, u64::MAX - 1, 2),
        (VECTOR, 0, 2),
        (VECTOR, 1, 1),
        (EXPERT, 0, 1),
        (TensorRole::Layer { layer: 48, role: LayerRole::SsmA }, 0, 1),
    ] {
        assert_rows_refused(artifact, role, (first, count), calls);
    }
}

fn assert_invalid_expert_spans_refused(artifact: &mut Qwen4ExpArtifact, calls: &mut usize) {
    for (role, expert, first, count) in [
        (EXPERT, 0, 0, 0),
        (EXPERT, 0, 0, 65),
        (EXPERT, 0, 69, 2),
        (EXPERT, 1, 63, 8),
        (EXPERT, 2, 69, 2),
        (EXPERT, 3, 0, 1),
        (EXPERT, u64::MAX, 0, 1),
        (EXPERT, 0, u64::MAX, 1),
        (EXPERT, 0, u64::MAX - 1, 2),
        (LARGE, 0, 0, 1),
        (VECTOR, 0, 0, 1),
    ] {
        assert_expert_rows_refused(artifact, role, expert, (first, count), calls);
    }
}

/// Corruptions of the large tile's complete descriptor, each of which must be refused before any byte is read.
const TILE_CORRUPTIONS: [fn(&mut ResolvedTensor); 10] = [
    |t| t.kind = u32::MAX,
    |t| t.dimensions[0] = 0,
    |t| t.dimensions[1] = 0,
    |t| t.dimensions[0] = u64::MAX,
    |t| t.dimensions[1] = u64::MAX,
    |t| t.byte_length -= 1,
    |t| t.byte_length = u64::MAX,
    |t| t.absolute_start = u64::MAX,
    |t| t.file_size = 0,
    |t| t.tensor_number = usize::MAX,
];

#[test]
fn corrupted_complete_descriptor_extents_refuse_before_any_span_bytes() {
    let (mut artifact, _owners) = tiny_tiles();
    let original = artifact.roles[&LARGE].clone();
    for (case, corrupt) in TILE_CORRUPTIONS.iter().enumerate() {
        let mut broken = original.clone();
        corrupt(&mut broken);
        artifact.roles.insert(LARGE, broken);
        let mut calls = 0;
        assert!(
            artifact
                .stream_rows(LARGE, 0, 64, |_| {
                    calls += 1;
                    Ok(())
                })
                .is_err(),
            "case {case}"
        );
        assert_eq!(calls, 0, "case {case}");
    }
    artifact.roles.insert(LARGE, original);
    // Quant-block misalignment is independently refused on a packed matrix.
    artifact.roles.get_mut(&matrix(5)).unwrap().dimensions[0] = 255;
    let mut calls = 0;
    assert_rows_refused(&mut artifact, matrix(5), (0, 2), &mut calls);
}

#[test]
fn tile_callback_error_stops_immediately_and_next_span_reseeks_exactly() {
    let (mut artifact, _owners) = tiny_tiles();
    let mut calls = 0;
    // 64 KiB buffer: the first of two chunks aborts and the second is never read.
    let error = with_test_stream_buffer(65536, || {
        artifact
            .stream_rows(LARGE, 0, 64, |chunk| {
                calls += 1;
                assert_eq!(chunk, literal_bytes(0, 65536, 13, 0));
                Err(io::Error::other("owned tile consumer abort"))
            })
            .unwrap_err()
    });
    assert!(matches!(error, BindingError::Io(_)));
    assert_eq!(calls, 1);
    assert_eq!(error.source().unwrap().to_string(), "owned tile consumer abort");
    assert_eq!(rows(&mut artifact, LARGE, 69, 1), literal_bytes(141312, 2048, 13, 0));
}
