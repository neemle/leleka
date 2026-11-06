//! Tests of mod by topic (moved out of the test file by STRA-338): file_size_mutation_is_refused_before_and_after_contiguous_read, positional_ple_reader_returns_exactly_the_bytes_stream_row_returns, row_table_source_refuses_non_tables_and_a_resized_shard.

#[allow(unused_imports)]
use super::*;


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
