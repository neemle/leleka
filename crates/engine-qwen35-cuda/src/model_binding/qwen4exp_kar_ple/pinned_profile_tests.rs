//! Implements `Write for BrokenSink`.
//! Functions: `diagnostic_cases`, `assert_kar_diagnostic_redacts`, `assert_input_diagnostic_survives_broken_sink`, `...

use super::{
    BindingIdentity, File, InputBindingError, InputResult, KarError, KarPlePartProvenance, KarPleProfile,
    KarPleProfileSpec, LoadPhase, NATIVE_DIGESTS, PLE_ROWS, Path, PathBuf, RefCell, VerifiedKarPleArtifact, error,
    input_diagnostic, kar_diagnostic, pinned_profile, pinned_profile_spec,
};

#[cfg(not(target_os = "windows"))]
struct BrokenSink;

#[cfg(not(target_os = "windows"))]
impl std::io::Write for BrokenSink {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(not(target_os = "windows"))]
fn diagnostic_cases() -> [(KarError, &'static str, InputBindingError); 4] {
    [
        (
            KarError::Io(std::io::Error::other("SECRET_PATH_CAPTURE")),
            "leleka-kar phase=Verify class=Io kind=Other errno=None\n",
            InputBindingError::Read,
        ),
        (
            KarError::Io(std::io::Error::from_raw_os_error(28)),
            "leleka-kar phase=Verify class=Io kind=StorageFull errno=Some(28)\n",
            InputBindingError::Read,
        ),
        (
            KarError::Integrity("KAR full archive SHA-256 mismatch"),
            "leleka-kar phase=Verify class=ArchiveSha\n",
            InputBindingError::Metadata,
        ),
        (
            KarError::Profile("SECRET_PATH_CAPTURE"),
            "leleka-kar phase=Verify class=Profile\n",
            InputBindingError::Metadata,
        ),
    ]
}

#[cfg(not(target_os = "windows"))]
fn assert_kar_diagnostic_redacts(cause: KarError, expected: &str, typed: InputBindingError) {
    let mut bytes = Vec::new();
    kar_diagnostic(&mut bytes, LoadPhase::Verify, &cause);
    assert_eq!(String::from_utf8(bytes).unwrap(), expected);
    kar_diagnostic(&mut BrokenSink, LoadPhase::Verify, &cause);
    assert_eq!(error(cause), typed);
}

#[cfg(not(target_os = "windows"))]
fn assert_input_diagnostic_survives_broken_sink() {
    let mut bytes = Vec::new();
    assert_eq!(
        input_diagnostic(&mut bytes, LoadPhase::ReaderDetached, InputBindingError::Metadata),
        InputBindingError::Metadata
    );
    assert_eq!(bytes, b"leleka-kar phase=ReaderDetached class=Metadata\n");
    assert_eq!(
        input_diagnostic(&mut BrokenSink, LoadPhase::ReaderDetached, InputBindingError::Metadata),
        InputBindingError::Metadata
    );
}

#[test]
#[cfg(not(target_os = "windows"))] // asserts the Linux errno 28 (ENOSPC) mapping to StorageFull
fn load_diagnostics_redact_causes_and_preserve_typed_failures() {
    for (cause, expected, typed) in diagnostic_cases() {
        assert_kar_diagnostic_redacts(cause, expected, typed);
    }
    assert_input_diagnostic_survives_broken_sink();
}

#[test]
fn pins_match_independent_conversion_receipts() {
    fn hex(bytes: &[u8; 32]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
    let spec = pinned_profile_spec().unwrap();
    assert_eq!(spec.archive_bytes, 55_295_529_472);
    assert_eq!(spec.virtual_f32_bytes, 707_775_598_080);
    assert_eq!(hex(&spec.archive_sha256), "536d612ca60eab460cb978f51748fc6fa4e9d611d4601e777884e8b51385afa5");
    assert_eq!(hex(&spec.provenance_sha256), "3edceb512c386ea4552a3e5d3d49fbd841f7bd1b314aeba8b2a87ac811a8a6b5");
    assert_eq!(hex(&spec.virtual_f32_sha256), "c89bfcea7b1c979ad2e9e64c59fcc3c03fc414b345c5f47f027ce0ba99015479");
    assert_eq!(hex(&spec.native_shard_sha256[0]), "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3");
    assert_eq!(hex(&spec.native_shard_sha256[1]), "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113");
    assert_eq!(
        hex(&spec.parts[0].derived_f32_sha256),
        "94f83e0c081fd92a824cb74a0d67c6fc2261af101dee251a411a6bb5f0664681"
    );
    assert_eq!(
        hex(&spec.parts[1].derived_f32_sha256),
        "06623754d1373dd50f21ec99380fb3e7823eb3c9993700ee071965242dc7eb15"
    );
    assert_eq!(pinned_profile().unwrap().native_shard_sha256(), &NATIVE_DIGESTS);
}

#[test]
fn partitions_cover_exact_rows_and_contiguous_virtual_bytes() {
    let spec = pinned_profile_spec().unwrap();
    assert_eq!(spec.parts.len(), 2);
    assert_eq!(spec.parts[0].name, "per_layer_token_embd.weight#strata-part-001-of-002");
    assert_eq!(spec.parts[1].name, "per_layer_token_embd.weight#strata-part-002-of-002");
    let mut next_row = 0;
    let mut next_byte = 502_974_615_040;
    for part in &spec.parts {
        assert_eq!(part.row_base, next_row);
        assert_eq!(part.derived_f32_offset, next_byte);
        next_row += part.row_count;
        next_byte += part.row_count * 160 * 4;
    }
    assert_eq!(spec.parts[0].row_count, 200_000_000);
    assert_eq!(spec.parts[1].row_count, 120_001_536);
    assert_eq!(next_row, PLE_ROWS);
    assert_eq!(next_byte, spec.virtual_f32_bytes);
}
