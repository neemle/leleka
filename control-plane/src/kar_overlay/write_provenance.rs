//! Writes a provenance JSON sidecar exactly once and durably: the file must not exist, is synced to disk, and is
//! removed again if the write fails, so a half-written sidecar never describes an archive.

use super::{OpenOptions, Path, Write, fs};

pub(super) fn write_provenance(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())?;
    let result = (|| -> Result<(), String> {
        serde_json::to_writer_pretty(&mut file, value).map_err(|error| error.to_string())?;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
        file.sync_all().map_err(|error| error.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}
