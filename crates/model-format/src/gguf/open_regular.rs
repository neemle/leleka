//! Opening a GGUF source for verification: the regular-file checks and the same-descriptor size observation.

#[allow(unused_imports)]
use super::*;

/// Open `path`, refusing anything that is not a regular file; returns the file and its metadata.
pub(super) fn open_regular_file(path: &Path) -> Result<(File, std::fs::Metadata)> {
    // Refuse an ordinary nonregular path before opening it (notably FIFOs).
    // The opened-file check below is authoritative for the accepted source.
    if !std::fs::metadata(path)?.is_file() {
        return Err("GGUF source must be a regular file".into());
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err("GGUF source must be a regular file".into());
    }
    Ok((file, metadata))
}

/// The open file must still have `size` bytes; `message` names the phase that observed a change.
pub(super) fn ensure_size(file: &File, size: u64, message: &'static str) -> Result<()> {
    if file.metadata()?.len() != size {
        return Err(message.into());
    }
    Ok(())
}
