//! Windows backing of the MTP pack: the pinned file stays where it is and no copy of it is made. It is opened
//! read-only with a sharing mode that keeps writers out, its length and SHA-256 are checked through that handle, and
//! the handle is the owner of the weights.

use super::pack_pins::decode_pin;
use super::{File, InputBindingError, InputResult, Path};
use crate::model_binding::kar_ple_source::open_regular;
pub(super) use crate::model_binding::kar_ple_source::read_exact_at;
use leleka_model_format::verify_stamp::sha256_of_file;

/// `_owner_root` is where the Linux form puts its frozen copy; Windows has none.
pub(super) fn freeze_file(source: &Path, _owner_root: &Path, pin: (&str, u64, &str)) -> InputResult<File> {
    let directory = std::fs::symlink_metadata(source).map_err(|_| InputBindingError::Read)?;
    if !directory.is_dir() || directory.file_type().is_symlink() {
        return Err(InputBindingError::Metadata);
    }
    let file = open_regular(&source.join(pin.0))?;
    if file.metadata().map_err(|_| InputBindingError::Read)?.len() != pin.1 {
        return Err(InputBindingError::Metadata);
    }
    if sha256_of_file(&file).map_err(|_| InputBindingError::Read)? != decode_pin(pin.2)? {
        return Err(InputBindingError::Metadata);
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, fs::OpenOptions, path::PathBuf};

    /// sha256("abc")
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn pack(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("leleka-mtp-win-{}-{name}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("w.bin"), b"abc").unwrap();
        dir
    }

    #[test]
    fn the_verified_handle_is_the_source_file_and_keeps_writers_out() {
        let dir = pack("owner");
        let path = dir.join("w.bin");
        let file = freeze_file(&dir, &dir, ("w.bin", 3, ABC)).unwrap();
        assert!(OpenOptions::new().write(true).open(&path).is_err());
        assert!(fs::remove_file(&path).is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let mut tail = [0u8; 2];
        read_exact_at(&file, &mut tail, 1).unwrap();
        assert_eq!(&tail, b"bc");
        assert!(read_exact_at(&file, &mut tail, 2).is_err());
        drop(file);
        assert!(OpenOptions::new().write(true).open(&path).is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_wrong_length_digest_pin_or_an_open_writer_is_refused() {
        let dir = pack("refused");
        let other = ABC.replace("ba78", "ba79");
        for (bytes, digest) in [(4, ABC), (3, other.as_str()), (3, "short")] {
            let refused = freeze_file(&dir, &dir, ("w.bin", bytes, digest));
            assert!(matches!(refused, Err(InputBindingError::Metadata)));
        }
        let writer = OpenOptions::new().write(true).open(dir.join("w.bin")).unwrap();
        assert!(matches!(freeze_file(&dir, &dir, ("w.bin", 3, ABC)), Err(InputBindingError::Read)));
        drop(writer);
        fs::remove_dir_all(&dir).unwrap();
    }
}
