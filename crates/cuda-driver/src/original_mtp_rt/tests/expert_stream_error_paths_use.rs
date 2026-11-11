//! Tests of tests by topic (moved out of the test file by STRA-338):
//! expert_stream_error_paths_use_original_order_and_text, expert_scale_scan_handles_chunk_boundaries_inside_blobs,
//! draft_vocab_follows_the_original_size_filter.

#[allow(unused_imports)]
use super::*;

#[test]
fn expert_stream_error_paths_use_original_order_and_text() {
    let dir = TempDir::new("experts-err");
    assert_open_failure_precedes_allocation(&dir);
    write(&dir, "experts.bin", &[7u8; 20]);
    assert_allocation_failure_wins_before_any_read(&dir);
    assert_truncated_file_is_reported_after_whole_chunks(&dir);
    assert_sink_failure_stops_the_loop(&dir);
    assert_eq!(expert_bank_bytes(512, 1_382_400).unwrap(), 707_788_800);
    assert_eq!(expert_bank_bytes(u64::MAX, 2), Err(RtError::ExpertSizeOverflow));
}

/// Open failure happens before the caller may allocate.
fn assert_open_failure_precedes_allocation(dir: &TempDir) {
    let mut ran = false;
    let outcome = stream_experts::<()>(
        &dir.0,
        8,
        8,
        || {
            ran = true;
            Ok(())
        },
        |_, _| Ok(()),
    );
    assert_eq!(outcome, Err(StreamError::Rt(RtError::CannotOpenExperts)));
    assert!(!ran);
}

/// Allocation failure reported by the callback wins before any read.
fn assert_allocation_failure_wins_before_any_read(dir: &TempDir) {
    let mut reads = 0;
    let outcome = stream_experts(
        &dir.0,
        20,
        8,
        || Err("alloc"),
        |_, _| {
            reads += 1;
            Ok(())
        },
    );
    assert_eq!(outcome, Err(StreamError::Sink("alloc")));
    assert_eq!(reads, 0);
}

/// Truncated: 20 bytes present, 21 requested.
fn assert_truncated_file_is_reported_after_whole_chunks(dir: &TempDir) {
    let mut chunks = 0;
    let outcome = stream_experts::<()>(
        &dir.0,
        21,
        8,
        || Ok(()),
        |_, _| {
            chunks += 1;
            Ok(())
        },
    );
    assert_eq!(outcome, Err(StreamError::Rt(RtError::ExpertsTruncated)));
    assert_eq!(chunks, 2); // two complete chunks were delivered before the short read
    assert_eq!(RtError::ExpertsTruncated.message(), "mtp: experts.bin is truncated");
}

/// A sink failure stops the loop.
fn assert_sink_failure_stops_the_loop(dir: &TempDir) {
    let outcome = stream_experts(&dir.0, 20, 8, || Ok(()), |o, _| if o == 8 { Err("h2d") } else { Ok(()) });
    assert_eq!(outcome, Err(StreamError::Sink("h2d")));
    assert!(matches!(
        stream_experts::<()>(&dir.0, 20, 0, || Ok(()), |_, _| Ok(())),
        Err(StreamError::Rt(RtError::Host))
    ));
}

#[test]
fn expert_scale_scan_handles_chunk_boundaries_inside_blobs() {
    let blob = 1_382_400u64;
    let bank = experts(2, blob as usize);
    for chunk in [1_000_000usize, 777_776, 1_382_400, 2_764_800] {
        let mut offset = 0usize;
        while offset < bank.len() {
            let end = (offset + chunk).min(bank.len());
            assert!(expert_scales_finite(offset as u64, &bank[offset..end], blob));
            offset = end;
        }
    }
    assert_inf_scale_is_found_from_any_chunking(&bank, blob);
    // an Inf in the Q2 code region is not a scale and is never examined
    let mut codes = bank.clone();
    codes[10] = 0x00;
    codes[11] = 0x7c;
    assert!(expert_scales_finite(0, &codes, blob));
    assert!(!expert_scales_finite(1, &bank[1..3], blob)); // odd offset refused
}

/// An Inf scale half in the second blob is found from any chunking.
fn assert_inf_scale_is_found_from_any_chunking(bank: &[u8], blob: u64) {
    for chunk in [1_000_000usize, 777_776, 2_764_800] {
        let mut broken = bank.to_vec();
        let at = blob as usize + EXPERT_SCALE_OFFSET as usize + 1000;
        broken[at] = 0x00;
        broken[at + 1] = 0x7c;
        let mut found = false;
        let mut offset = 0usize;
        while offset < broken.len() {
            let end = (offset + chunk).min(broken.len());
            found |= !expert_scales_finite(offset as u64, &broken[offset..end], blob);
            offset = end;
        }
        assert!(found, "chunk {chunk}");
    }
}

#[test]
fn draft_vocab_follows_the_original_size_filter() {
    let dir = TempDir::new("vocab");
    assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(), DraftVocab::Absent);
    assert_eq!(observed_draft_vocab_bytes_with(&dir.0, &dv::Setting::Default), None);
    for bad in [&b""[..], &b"abc"[..], &b"abcdef"[..]] {
        write(&dir, "draft_vocab.bin", bad);
        assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(), DraftVocab::Absent);
        // the bind_bytes probe still sees the file size (the caller filters)
        assert_eq!(observed_draft_vocab_bytes_with(&dir.0, &dv::Setting::Default), Some(bad.len() as u64));
    }
    let ids = [5i32, 0, 9, 5];
    let raw: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    write(&dir, "draft_vocab.bin", &raw);
    assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(), DraftVocab::Subset(ids.to_vec()));
    validate_subset(&ids, 10).unwrap();
    assert_eq!(validate_subset(&ids, 9), Err(RtError::DraftVocabOutOfRange));
    assert_eq!(validate_subset(&[-1], 10), Err(RtError::DraftVocabOutOfRange));
    assert_eq!(validate_subset(&[], 10), Err(RtError::DraftVocabOutOfRange));
    write(&dir, "draft_vocab.bin", &vec![0u8; (DRAFT_VOCAB_MAX_IDS as usize + 1) * 4]);
    assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default), Err(RtError::DraftVocabTooLarge));
}
