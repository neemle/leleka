//! Tests of mod by topic (moved out of the test file by STRA-338): matrix_and_secondary_spans_equal_literal_and_legacy_rows_for_all_encoded_kinds, every_expert_first_tail_and_last_span_stays_in_its_own_encoded_plane, retained_fd_and_chunked_streams_preserve_large_tiles_after_both_paths_are_replaced, invalid_count_rank_indices_and_cross_expert_spans_never_invoke_consumer ....

#[allow(unused_imports)]
use super::*;


#[test]
fn matrix_and_secondary_spans_equal_literal_and_legacy_rows_for_all_encoded_kinds() {
    let (mut artifact, _owners) = tiny_tiles();
    for (number, &(_, width)) in FORMATS.iter().enumerate() {
        for (first, count) in SPANS {
            let actual = rows(&mut artifact, matrix(number), first, count);
            let mut old = Vec::new();
            for row in first..first + count {
                artifact
                    .stream_row(matrix(number), row, |chunk| {
                        old.extend_from_slice(chunk);
                        Ok(())
                    })
                    .unwrap();
            }
            assert_eq!(
                actual, old,
                "kind {}, span {first}+{count}",
                FORMATS[number].0
            );
            assert_eq!(
                actual,
                literal_bytes(first * width, count * width, number as u64, 0)
            );
        }
    }
    for (first, count) in SPANS {
        let actual = rows(&mut artifact, PLE, first, count);
        let mut old = Vec::new();
        for row in first..first + count {
            artifact
                .stream_row(PLE, row, |chunk| {
                    old.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(actual, old);
        assert_eq!(actual, literal_bytes(first * 90, count * 90, 0, 1));
    }
    let mut old = Vec::new();
    artifact
        .stream_row(VECTOR, 0, |chunk| {
            old.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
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
                .stream_expert_rows(EXPERT, expert, first, count, |chunk| {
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
            assert_eq!(
                actual,
                literal_bytes((expert * ROWS + first) * 210, count * 210, 14, 0)
            );
        }
    }
}

#[test]
fn retained_fd_and_chunked_streams_preserve_large_tiles_after_both_paths_are_replaced() {
    let (mut artifact, owners) = tiny_tiles();
    for owner in &owners {
        owner.replace_path();
    }
    let mut sizes = Vec::new();
    let mut actual = Vec::new();
    // Production buffers 16 MiB, so this 128 KiB tile arrives as one chunk.
    artifact
        .stream_rows(LARGE, 0, 64, |chunk| {
            sizes.push(chunk.len());
            actual.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    assert_eq!(sizes, [131072]);
    assert_eq!(actual, literal_bytes(0, 131072, 13, 0));
    // Same retained descriptor with the stream buffer shrunk to 64 KiB.
    sizes.clear();
    actual.clear();
    with_test_stream_buffer(65536, || {
        artifact
            .stream_rows(LARGE, 0, 64, |chunk| {
                sizes.push(chunk.len());
                actual.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(sizes, [65536, 65536]);
    assert_eq!(actual, literal_bytes(0, 131072, 13, 0));
    assert_eq!(
        rows(&mut artifact, LARGE, 64, 6),
        literal_bytes(131072, 12288, 13, 0)
    );
    assert_eq!(
        rows(&mut artifact, PLE, 63, 7),
        literal_bytes(5670, 630, 0, 1)
    );
}

#[test]
fn invalid_count_rank_indices_and_cross_expert_spans_never_invoke_consumer() {
    let (mut artifact, _owners) = tiny_tiles();
    let mut calls = 0;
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
        (
            TensorRole::Layer {
                layer: 48,
                role: LayerRole::SsmA,
            },
            0,
            1,
        ),
    ] {
        assert!(
            artifact
                .stream_rows(role, first, count, |_| {
                    calls += 1;
                    Ok(())
                })
                .is_err()
        );
        assert_eq!(calls, 0);
    }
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
        assert!(
            artifact
                .stream_expert_rows(role, expert, first, count, |_| {
                    calls += 1;
                    Ok(())
                })
                .is_err()
        );
        assert_eq!(calls, 0);
    }
}

#[test]
fn corrupted_complete_descriptor_extents_refuse_before_any_span_bytes() {
    let (mut artifact, _owners) = tiny_tiles();
    let original = artifact.roles[&LARGE].clone();
    for case in 0..10 {
        let mut broken = original.clone();
        match case {
            0 => broken.kind = u32::MAX,
            1 => broken.dimensions[0] = 0,
            2 => broken.dimensions[1] = 0,
            3 => broken.dimensions[0] = u64::MAX,
            4 => broken.dimensions[1] = u64::MAX,
            5 => broken.byte_length -= 1,
            6 => broken.byte_length = u64::MAX,
            7 => broken.absolute_start = u64::MAX,
            8 => broken.file_size = 0,
            9 => broken.tensor_number = usize::MAX,
            _ => unreachable!(),
        }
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
    assert!(
        artifact
            .stream_rows(matrix(5), 0, 2, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(calls, 0);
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
    assert_eq!(
        error.source().unwrap().to_string(),
        "owned tile consumer abort"
    );
    assert_eq!(
        rows(&mut artifact, LARGE, 69, 1),
        literal_bytes(141312, 2048, 13, 0)
    );
}
