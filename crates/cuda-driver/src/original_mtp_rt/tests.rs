//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::fixtures::*;
use super::*;

const REQUIRED: &[&str] = &[
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

#[test]
fn parses_getline_loop_and_skips_empty_lines() {
    let (text, blob) = dense();
    let index = DenseIndex::parse(&format!("\n{text}\n\n")).unwrap();
    assert_eq!(index.tensors().len(), TENSORS.len());
    index.validate_extents(blob.len() as u64).unwrap();
    index.check_required(REQUIRED).unwrap();
    let q = index
        .find("self_attn.q_proj.weight", OriginalMtpTensorKind::Q8_0)
        .unwrap();
    assert_eq!((q.rows, q.columns, q.bytes), (3, 32, 102));
    assert_eq!(q.offset % 256, 0);
    // kind-specific lookup: a bf16 tensor is not a q8 one.
    assert!(
        index
            .find("mlp.gate.weight", OriginalMtpTensorKind::Q8_0)
            .is_none()
    );
    assert!(
        index
            .find("mlp.gate.weight", OriginalMtpTensorKind::Bf16)
            .is_some()
    );
    // CRLF and a missing final newline parse like std::getline + >>.
    let crlf = text.replace('\n', "\r\n");
    assert_eq!(
        DenseIndex::parse(&crlf).unwrap().tensors().len(),
        TENSORS.len()
    );
    assert_eq!(
        DenseIndex::parse(text.trim_end()).unwrap().tensors().len(),
        TENSORS.len()
    );
    assert_eq!(DenseIndex::parse("").unwrap().tensors().len(), 0);
}

#[test]
fn malformed_index_lines_carry_the_original_message() {
    let (text, _) = dense();
    for bad in [
        "name q8_0 1 32 0\n".to_owned(),          // five fields
        "name q8_0 1 32 0 34 extra\n".to_owned(), // seven fields
        "name q8_0 x 32 0 34\n".to_owned(),
        "name q8_0 -1 32 0 34\n".to_owned(),
        "name q8_0 +1 32 0 34\n".to_owned(),
        " \n".to_owned(), // whitespace-only is not "empty"
        format!("{text}tail\n"),
    ] {
        let error = DenseIndex::parse(&bad).unwrap_err();
        assert!(
            matches!(error, RtError::MalformedLine(_)),
            "{bad:?} -> {error:?}"
        );
        assert!(
            error
                .message()
                .starts_with("mtp: malformed dense.txt line: ")
        );
    }
    assert_eq!(
        DenseIndex::parse("n é 1 1 0 1\n").unwrap_err(),
        RtError::IndexNotAscii
    );
    assert!(matches!(
        DenseIndex::parse("a.b-c q8_0 1 32 0 34\n"),
        Err(RtError::InvalidName(_))
    ));
    assert!(matches!(
        DenseIndex::parse("a q4 1 32 0 34\n"),
        Err(RtError::UnknownKind(_))
    ));
    assert!(matches!(
        DenseIndex::parse("a f32 1 4 0 16\na bf16 1 4 256 8\n"),
        Err(RtError::DuplicateTensor(_))
    ));
    let many: String = (0..=MAX_TENSORS)
        .map(|i| format!("t{i} f32 1 1 0 4\n"))
        .collect();
    assert_eq!(
        DenseIndex::parse(&many).unwrap_err(),
        RtError::TooManyTensors
    );
}

#[test]
fn extent_validation_is_exact_and_bounded() {
    let (text, blob) = dense();
    let end = blob.len() as u64;
    let index = DenseIndex::parse(&text).unwrap();
    assert!(index.validate_extents(end - 1).is_err());
    index.validate_extents(end + 5).unwrap();
    for edit in [
        (
            "self_attn.q_proj.weight q8_0 3 32",
            "self_attn.q_proj.weight q8_0 3 31",
        ),
        (
            "self_attn.q_proj.weight q8_0 3 32",
            "self_attn.q_proj.weight q8_0 0 32",
        ),
        ("mlp.gate.weight bf16 5 8", "mlp.gate.weight bf16 6 8"),
        ("fc_hidden.weight q8_0 2 64", "fc_hidden.weight q8_0 2 32"),
        (
            "self_attn.k_norm.weight f32 1 8",
            "self_attn.k_norm.weight f32 2 8",
        ),
    ] {
        let broken = DenseIndex::parse(&text.replacen(edit.0, edit.1, 1)).unwrap();
        assert!(
            matches!(broken.validate_extents(end), Err(RtError::Geometry(_))),
            "{edit:?}"
        );
    }
    let beyond = DenseIndex::parse("x f32 1 4 4294967296 16\n").unwrap();
    assert!(matches!(
        beyond.validate_extents(end),
        Err(RtError::OutOfRange(_))
    ));
    let wrap = DenseIndex::parse("x f32 1 4 18446744073709551615 16\n").unwrap();
    assert!(matches!(
        wrap.validate_extents(end),
        Err(RtError::OutOfRange(_))
    ));
    let huge = DenseIndex::parse("x q8_0 4294967296 32 0 1\n").unwrap();
    assert!(matches!(
        huge.validate_extents(u64::MAX),
        Err(RtError::Geometry(_))
    ));
}

#[test]
fn required_names_are_checked_in_source_order_by_kind() {
    let (text, _) = dense();
    for (i, name) in REQUIRED.iter().enumerate() {
        // dropping the line and retyping it as bf16 both make it "missing (q8_0)"
        let dropped: String = text
            .lines()
            .filter(|l| !l.starts_with(&format!("{name} ")))
            .map(|l| format!("{l}\n"))
            .collect();
        let retyped = text.replacen(&format!("{name} q8_0"), &format!("{name} bf16"), 1);
        for broken in [dropped, retyped] {
            let index = DenseIndex::parse(&broken).unwrap();
            let error = index.check_required(REQUIRED).unwrap_err();
            assert_eq!(error, RtError::MissingRequired(REQUIRED[i]));
            assert_eq!(error.message(), format!("mtp: {name} is missing (q8_0)"));
        }
    }
    // two missing: the FIRST in source order is reported.
    let two = DenseIndex::parse(
        &text
            .lines()
            .filter(|l| {
                !l.starts_with("fc_hidden.weight ") && !l.starts_with("fc_embedding.weight ")
            })
            .map(|l| format!("{l}\n"))
            .collect::<String>(),
    )
    .unwrap();
    assert_eq!(
        two.check_required(REQUIRED).unwrap_err(),
        RtError::MissingRequired(REQUIRED[0])
    );
}

#[test]
fn finite_admission_rejects_each_dtype() {
    let (text, blob) = dense();
    let index = DenseIndex::parse(&text).unwrap();
    index.validate_finite(&blob).unwrap();
    for (name, offset_in_tensor, bytes) in [
        ("fc_embedding.weight", 0usize, [0x00u8, 0x7c]), // q8 f16 scale = inf
        ("mlp.gate.weight", 2, [0x80, 0x7f]),            // bf16 inf
        ("attn_hyper_connection.hc_norm.weight", 4, [0x00, 0x80]), // f32 bytes below
    ] {
        let entry = index.tensors().iter().find(|t| t.name == name).unwrap();
        let mut broken = blob.clone();
        let at = entry.offset as usize + offset_in_tensor;
        if name.starts_with("attn_hyper") {
            broken[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        } else {
            broken[at..at + 2].copy_from_slice(&bytes);
        }
        assert_eq!(
            index.validate_finite(&broken).unwrap_err(),
            RtError::NonFinite(name.to_owned())
        );
    }
    assert!(matches!(
        index.validate_finite(&blob[..blob.len() - 1]),
        Err(RtError::OutOfRange(_))
    ));
}

#[test]
fn index_and_dense_readers_follow_original_file_semantics() {
    let dir = TempDir::new("read");
    let (text, blob) = dense();
    let missing = read_index(&dir.0).unwrap_err();
    assert!(
        missing
            .message()
            .contains("/dense.txt (run tools/mtp_rt.py)")
    );
    write(&dir, "dense.txt", text.as_bytes());
    assert_eq!(read_index(&dir.0).unwrap().tensors().len(), TENSORS.len());
    assert_eq!(
        read_dense(&dir.0).unwrap_err().message(),
        "mtp: cannot read dense.bin"
    );
    write(&dir, "dense.bin", &blob);
    assert_eq!(read_dense(&dir.0).unwrap(), blob);
    write(&dir, "dense.bin", b"");
    assert!(read_dense(&dir.0).unwrap().is_empty()); // n == 0 succeeds like Original
    write(&dir, "dense.txt", &vec![b' '; INDEX_LIMIT as usize + 1]);
    assert_eq!(read_index(&dir.0).unwrap_err(), RtError::IndexTooLarge);
    write(&dir, "dense.txt", "é".as_bytes());
    assert_eq!(read_index(&dir.0).unwrap_err(), RtError::IndexNotAscii);
}

#[cfg(unix)]
#[test]
fn symlinked_and_non_regular_files_are_refused() {
    let dir = TempDir::new("link");
    let (text, blob) = dense();
    write(&dir, "real.bin", &blob);
    std::os::unix::fs::symlink(dir.0.join("real.bin"), dir.0.join("dense.bin")).unwrap();
    assert_eq!(read_dense(&dir.0).unwrap_err(), RtError::CannotReadDense);
    write(&dir, "real.txt", text.as_bytes());
    std::os::unix::fs::symlink(dir.0.join("real.txt"), dir.0.join("dense.txt")).unwrap();
    assert!(matches!(
        read_index(&dir.0),
        Err(RtError::CannotOpenIndex { .. })
    ));
    fs::create_dir(dir.0.join("experts.bin")).unwrap();
    let outcome = stream_experts::<()>(&dir.0, 4, 4, || Ok(()), |_, _| Ok(()));
    assert_eq!(outcome, Err(StreamError::Rt(RtError::CannotOpenExperts)));
}

#[test]
fn expert_stream_matches_the_chunk_plan_and_ignores_trailing_bytes() {
    let dir = TempDir::new("experts");
    let blob = 1_382_400usize;
    let bank = experts(3, blob);
    let mut file = bank.clone();
    file.extend_from_slice(b"trailing bytes Original never reads");
    write(&dir, "experts.bin", &file);
    let total = bank.len() as u64;
    for chunk in [2usize << 20, 1 << 20, 4 << 20] {
        let mut seen = Vec::new();
        let mut stored = vec![0u8; bank.len()];
        let allocated = std::cell::Cell::new(false);
        stream_experts::<()>(
            &dir.0,
            total,
            chunk,
            || {
                allocated.set(true);
                Ok(())
            },
            |offset, data| {
                assert!(allocated.get(), "allocation precedes the first read");
                seen.push((offset, data.len() as u64));
                stored[offset as usize..offset as usize + data.len()].copy_from_slice(data);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(stored, bank);
        let expected: Vec<_> = (0..total)
            .step_by(chunk)
            .map(|o| (o, (chunk as u64).min(total - o)))
            .collect();
        assert_eq!(seen, expected);
    }
}

#[test]
fn expert_stream_error_paths_use_original_order_and_text() {
    let dir = TempDir::new("experts-err");
    // open failure happens before the caller may allocate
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
    write(&dir, "experts.bin", &[7u8; 20]);
    // allocation failure reported by the callback wins before any read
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
    // truncated: 20 bytes present, 21 requested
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
    assert_eq!(
        RtError::ExpertsTruncated.message(),
        "mtp: experts.bin is truncated"
    );
    // a sink failure stops the loop
    let outcome = stream_experts(
        &dir.0,
        20,
        8,
        || Ok(()),
        |o, _| if o == 8 { Err("h2d") } else { Ok(()) },
    );
    assert_eq!(outcome, Err(StreamError::Sink("h2d")));
    assert!(matches!(
        stream_experts::<()>(&dir.0, 20, 0, || Ok(()), |_, _| Ok(())),
        Err(StreamError::Rt(RtError::Host))
    ));
    assert_eq!(expert_bank_bytes(512, 1_382_400).unwrap(), 707_788_800);
    assert_eq!(
        expert_bank_bytes(u64::MAX, 2),
        Err(RtError::ExpertSizeOverflow)
    );
}

#[test]
fn expert_scale_scan_handles_chunk_boundaries_inside_blobs() {
    let blob = 1_382_400u64;
    let bank = experts(2, blob as usize);
    for chunk in [1_000_000usize, 777_776, 1_382_400, 2_764_800] {
        let mut offset = 0usize;
        while offset < bank.len() {
            let end = (offset + chunk).min(bank.len());
            assert!(expert_scales_finite(
                offset as u64,
                &bank[offset..end],
                blob
            ));
            offset = end;
        }
    }
    // an Inf scale half in the second blob is found from any chunking
    for chunk in [1_000_000usize, 777_776, 2_764_800] {
        let mut broken = bank.clone();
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
    // an Inf in the Q2 code region is not a scale and is never examined
    let mut codes = bank.clone();
    codes[10] = 0x00;
    codes[11] = 0x7c;
    assert!(expert_scales_finite(0, &codes, blob));
    assert!(!expert_scales_finite(1, &bank[1..3], blob)); // odd offset refused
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
    assert_eq!(
        read_draft_vocab_with(&dir.0, &dv::Setting::Default).unwrap(),
        DraftVocab::Subset(ids.to_vec())
    );
    validate_subset(&ids, 10).unwrap();
    assert_eq!(validate_subset(&ids, 9), Err(RtError::DraftVocabOutOfRange));
    assert_eq!(
        validate_subset(&[-1], 10),
        Err(RtError::DraftVocabOutOfRange)
    );
    assert_eq!(validate_subset(&[], 10), Err(RtError::DraftVocabOutOfRange));
    write(
        &dir,
        "draft_vocab.bin",
        &vec![0u8; (DRAFT_VOCAB_MAX_IDS as usize + 1) * 4],
    );
    assert_eq!(read_draft_vocab_with(&dir.0, &dv::Setting::Default), Err(RtError::DraftVocabTooLarge));
}
