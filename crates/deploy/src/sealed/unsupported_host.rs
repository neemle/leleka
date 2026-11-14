//! Sealing on a host without memfd: every operation answers that sealed archives require Linux.

#[cfg(not(target_os = "linux"))]
pub fn seal_file(
    _path: &std::path::Path,
    _expect_bytes: Option<u64>,
    _progress: &mut impl FnMut(u64, u64),
) -> Result<std::fs::File, String> {
    Err("sealed memfd archives require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn seal_file_with_identity(
    _path: &std::path::Path,
    _expect_bytes: Option<u64>,
    _progress: &mut impl FnMut(u64, u64),
) -> Result<
    (
        std::fs::File,
        Option<leleka_model_format::verify_stamp::FileIdentity>,
    ),
    String,
> {
    Err("sealed memfd archives require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn seal_file_report(
    _path: &std::path::Path,
    _expect_bytes: Option<u64>,
    _progress: &mut impl FnMut(u64, u64),
) -> Result<
    (
        std::fs::File,
        Option<leleka_model_format::verify_stamp::FileIdentity>,
        leleka_model_format::bulk_read::Report,
    ),
    String,
> {
    Err("sealed memfd archives require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn seal_extents_report(
    _path: &std::path::Path,
    _expect_bytes: Option<u64>,
    _extents: &[leleka_model_format::kar::Extent],
    _progress: &mut impl FnMut(u64, u64),
) -> Result<
    (
        std::fs::File,
        Option<leleka_model_format::verify_stamp::FileIdentity>,
        leleka_model_format::bulk_read::Report,
    ),
    String,
> {
    Err("sealed memfd archives require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn check_inherited_archive(_fd: u32, _expect_bytes: u64) -> Result<(), String> {
    Err("inherited descriptors require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn inherited_archive_allocated_bytes(_fd: u32) -> Result<u64, String> {
    Err("inherited descriptors require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn open_inherited(_fd: u32) -> Result<std::fs::File, String> {
    Err("inherited descriptors require Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn exec_inherit(_args: &[String]) -> Result<std::convert::Infallible, String> {
    Err("exec-inherit requires Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn seal_exec(_args: &[String]) -> Result<std::convert::Infallible, String> {
    Err("seal-exec requires Linux".into())
}
