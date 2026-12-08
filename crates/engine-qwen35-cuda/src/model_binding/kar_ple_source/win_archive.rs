//! Windows form of the inherited archive: a regular file opened with a sharing mode that keeps writers out, a length
//! check, independent positional reopens and the provenance digest check.

use super::{InputBindingError, InputResult};
use std::{
    fs::File,
    os::windows::fs::{FileExt, OpenOptionsExt},
    path::Path,
};

const FILE_SHARE_READ: u32 = 1;
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

pub(super) fn io_error(error: std::io::Error) -> InputBindingError {
    // Only a closed kind and the numeric OS code reach the diagnostic, never a path.
    eprintln!("leleka-kar kind={:?} os_error={:?}", error.kind(), error.raw_os_error());
    InputBindingError::Read
}

/// A regular file opened for reading; other readers are allowed, writers are not, reparse points are not followed.
pub(in crate::model_binding) fn open_regular(path: &Path) -> InputResult<File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(InputBindingError::Range);
    }
    Ok(file)
}

pub(super) fn open_read_only_archive(path: &Path, expected_bytes: u64) -> InputResult<File> {
    let file = open_regular(path)?;
    check_len(&file, expected_bytes)?;
    Ok(file)
}

fn check_len(file: &File, expected_bytes: u64) -> InputResult<()> {
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() || meta.len() != expected_bytes {
        return Err(InputBindingError::Range);
    }
    Ok(())
}

/// An independent handle on the admitted archive (reads are positional, so the shared pointer is irrelevant).
pub(super) fn reopen_read_only_archive(source: &File, expected_bytes: u64) -> InputResult<File> {
    let file = source.try_clone().map_err(io_error)?;
    check_len(&file, expected_bytes)?;
    Ok(file)
}

pub(in crate::model_binding) fn read_exact_at(
    file: &File,
    mut buffer: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    while !buffer.is_empty() {
        let count = file.seek_read(buffer, offset)?;
        if count == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buffer = &mut buffer[count..];
        offset += count as u64;
    }
    Ok(())
}

pub(super) fn verify_open_provenance(file: &File, expected_digest: [u8; 32]) -> InputResult<()> {
    use sha2::{Digest, Sha256};
    let length = file.metadata().map_err(io_error)?.len();
    if length == 0 || length > 1024 * 1024 {
        return Err(InputBindingError::Range);
    }
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut offset = 0u64;
    while offset < length {
        let count =
            usize::try_from((length - offset).min(buffer.len() as u64)).map_err(|_| InputBindingError::Range)?;
        read_exact_at(file, &mut buffer[..count], offset).map_err(io_error)?;
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    if file.metadata().map_err(io_error)?.len() != length || digest.finalize().as_slice() != expected_digest {
        return Err(InputBindingError::Metadata);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_regular_file_of_the_wrong_length_is_refused_and_reads_are_positional() {
        let dir = std::env::temp_dir().join(format!("leleka-kar-win-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.bin");
        std::fs::write(&path, b"abc").unwrap();
        assert!(open_read_only_archive(&path, 3).is_ok());
        assert!(matches!(open_read_only_archive(&path, 4), Err(InputBindingError::Range)));
        let file = open_regular(&path).unwrap();
        let mut buffer = [0u8; 2];
        read_exact_at(&file, &mut buffer, 1).unwrap();
        assert_eq!(&buffer, b"bc");
        assert!(read_exact_at(&file, &mut buffer, 2).is_err());
        drop(file);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_share_mode_keeps_writers_out_while_the_archive_is_open() {
        let dir = std::env::temp_dir().join(format!("leleka-kar-win-share-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b.bin");
        std::fs::write(&path, b"abc").unwrap();
        let file = open_regular(&path).unwrap();
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
        drop(file);
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
