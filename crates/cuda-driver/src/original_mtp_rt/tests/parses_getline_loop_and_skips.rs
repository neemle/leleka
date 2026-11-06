//! Tests of tests by topic (moved out of the test file by STRA-338): parses_getline_loop_and_skips_empty_lines, malformed_index_lines_carry_the_original_message, extent_validation_is_exact_and_bounded, required_names_are_checked_in_source_order_by_kind ....

#[allow(unused_imports)]
use super::*;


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
