//! New contiguous encoded-span gates only. Tiny verified files are private
//! cfg(test) owners, never production model identities or numerical oracles.
use super::*;
use crate::gguf::with_test_stream_buffer;

const ROWS: u64 = 70;
const FORMATS: [(u32, u64); 13] = [
    (0, 1024),
    (1, 512),
    (8, 272),
    (12, 144),
    (13, 176),
    (14, 210),
    (18, 98),
    (20, 144),
    (21, 110),
    (22, 82),
    (23, 136),
    (30, 512),
    (42, 72),
];
const SPANS: [(u64, u64); 4] = [(0, 64), (63, 7), (64, 6), (69, 1)];
const LARGE: TensorRole = TensorRole::Global(GlobalRole::Output);
const EXPERT: TensorRole = TensorRole::Layer {
    layer: 0,
    role: LayerRole::FfnUpExperts,
};
const VECTOR: TensorRole = TensorRole::Global(GlobalRole::OutputHcNorm);
const PLE: TensorRole = TensorRole::Global(GlobalRole::PerLayerTokenEmbedding);

fn matrix(number: usize) -> TensorRole {
    TensorRole::Layer {
        layer: number as u8,
        role: LayerRole::FfnUpShared,
    }
}

fn tiny_tiles() -> (Qwen4ExpArtifact, [TinyOwner; 2]) {
    let mut tensors = FORMATS
        .iter()
        .map(|&(kind, _)| (format!("fixture.tile.kind{kind}"), kind, vec![256, ROWS]))
        .collect::<Vec<_>>();
    tensors.extend([
        ("fixture.tile.large".to_owned(), 0, vec![512, ROWS]),
        ("fixture.tile.experts".to_owned(), 14, vec![256, ROWS, 3]),
        ("fixture.tile.vector".to_owned(), 0, vec![256]),
    ]);
    let first = TinyOwner::new(0, &tensors, BTreeMap::new());
    let second = TinyOwner::new(
        1,
        &[("fixture.tile.ple".to_owned(), 20, vec![160, ROWS])],
        BTreeMap::new(),
    );
    let owners = [first.open(), second.open()];
    let mut roles = BTreeMap::new();
    for number in 0..13 {
        roles.insert(matrix(number), resolved(&owners[0], 0, number));
    }
    roles.insert(LARGE, resolved(&owners[0], 0, 13));
    roles.insert(EXPERT, resolved(&owners[0], 0, 14));
    roles.insert(VECTOR, resolved(&owners[0], 0, 15));
    roles.insert(PLE, resolved(&owners[1], 1, 0));
    let metadata = snapshots();
    (
        Qwen4ExpArtifact {
            shards: owners,
            topology: topology(&metadata[0]).unwrap(),
            tokenizer: metadata.into_iter().next().unwrap().tokenizer.unwrap(),
            roles,
            resident_experts: None,
        },
        [first, second],
    )
}

// Independent literal fixture emission contract, not either row-read product.
fn literal_bytes(start: u64, length: u64, tensor: u64, shard: u64) -> Vec<u8> {
    (start..start + length)
        .map(|i| ((i * 17 + tensor * 43 + shard * 97) % 251) as u8)
        .collect()
}

fn rows(artifact: &mut Qwen4ExpArtifact, role: TensorRole, first: u64, count: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    artifact
        .stream_rows(role, first, count, |chunk| {
            assert!(!chunk.is_empty() && chunk.len() <= 65536);
            bytes.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    bytes
}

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

#[test]
fn file_size_mutation_is_refused_before_and_after_contiguous_read() {
    let (mut artifact, owners) = tiny_tiles();
    let mut calls = 0;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&owners[1].path)
        .unwrap()
        .set_len(32)
        .unwrap();
    assert!(
        artifact
            .stream_rows(PLE, 0, 64, |_| {
                calls += 1;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(calls, 0);
    let before = std::fs::metadata(&owners[0].path).unwrap().len();
    let error = with_test_stream_buffer(65536, || {
        artifact
            .stream_rows(LARGE, 0, 64, |chunk| {
                calls += 1;
                assert_eq!(chunk.len(), 65536);
                if calls == 1 {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(&owners[0].path)?
                        .set_len(before + 1)?;
                }
                Ok(())
            })
            .unwrap_err()
    });
    assert!(matches!(error, BindingError::Io(_)));
    assert_eq!(
        calls, 2,
        "post-read failure does not undo already delivered callback bytes"
    );
}

#[test]
fn positional_ple_reader_returns_exactly_the_bytes_stream_row_returns() {
    use crate::ple_reader::{PleReader, PleReaderConfig};
    let (mut artifact, _owners) = tiny_tiles();
    let source = artifact.row_table_source(PLE).unwrap();
    assert_eq!((source.n_rows, source.row_bytes), (ROWS, 90));
    let mut config = PleReaderConfig::new(source.table_offset, source.n_rows);
    config.row_bytes = source.row_bytes as usize;
    config.expected_len = Some(source.file_size);
    config.cache_rows = 16;
    let reader = PleReader::open(std::sync::Arc::new(source.file), config).unwrap();
    for pass in 0..2 {
        let order: Vec<u32> = (0..ROWS as u32 + 3).rev().collect();
        let batch = reader.read_rows(&order).unwrap();
        for (slot, &row) in order.iter().enumerate() {
            let mut old = Vec::new();
            if u64::from(row) < ROWS {
                artifact
                    .stream_row(PLE, u64::from(row), |chunk| {
                        old.extend_from_slice(chunk);
                        Ok(())
                    })
                    .unwrap();
            } else {
                old = vec![0; 90];
            }
            assert_eq!(
                &batch[slot * 90..(slot + 1) * 90],
                &old[..],
                "pass {pass} row {row}"
            );
        }
    }
    assert!(reader.snapshot().cache_hits > 0);
}

#[test]
fn row_table_source_refuses_non_tables_and_a_resized_shard() {
    let (artifact, owners) = tiny_tiles();
    assert!(artifact.row_table_source(VECTOR).is_err(), "rank 1");
    assert!(artifact.row_table_source(EXPERT).is_err(), "rank 3");
    std::fs::OpenOptions::new()
        .write(true)
        .open(&owners[1].path)
        .unwrap()
        .set_len(32)
        .unwrap();
    assert!(matches!(
        artifact.row_table_source(PLE),
        Err(BindingError::Io(_))
    ));
}
