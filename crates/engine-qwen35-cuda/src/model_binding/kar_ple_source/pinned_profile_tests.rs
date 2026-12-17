//! Checks the PLE profile: the partitions cover the rows exactly, and load diagnostics redact their causes yet keep
//! the typed failure even when the diagnostic sink is broken.

use super::{
    InputBindingError, KarError, LoadPhase, PLE_ROWS, error, input_diagnostic, kar_diagnostic, pinned_profile_spec,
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
fn partitions_cover_exact_rows_and_contiguous_virtual_bytes() {
    let spec = pinned_profile_spec().unwrap();
    assert_eq!(spec.parts.len(), 2);
    assert_eq!(spec.parts[0].name, "per_layer_token_embd.weight#leleka-part-001-of-002");
    assert_eq!(spec.parts[1].name, "per_layer_token_embd.weight#leleka-part-002-of-002");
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
