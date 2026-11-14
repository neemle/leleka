//! `write_archive_inner`: check the request, write the archive to a `.part` file, verify it and publish it with a hard
//! link that never replaces an existing destination. Separate from `kar_writer` so that order reads on its own.

#[allow(unused_imports)]
use super::archive_file::write_archive_file;
#[allow(unused_imports)]
use super::archive_plan::plan;
use super::{OpenOptions, Path, SourceIdentity, Tensor, fs, kar};

pub(super) fn write_archive_inner(
    destination: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
    consume_files: bool,
) -> Result<kar::Summary, String> {
    check_request(destination, source, tensors)?;
    let mut plan = plan(tensors, source)?;
    let temporary = temporary_path(destination)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| error.to_string())?;
    let result = write_archive_file(&mut file, &mut plan, source, consume_files);
    drop(file);
    publish(&temporary, destination, result)
}

fn check_request(
    destination: &Path,
    source: &SourceIdentity<'_>,
    tensors: &[Tensor<'_>],
) -> Result<(), String> {
    if fs::symlink_metadata(destination).is_ok() || tensors.is_empty() || tensors.len() > 100_000 {
        return Err("KAR destination exists or tensor count is invalid".into());
    }
    if source.bytes == 0 || source.total_elements == 0 {
        return Err("KAR source identity needs nonzero bytes and elements".into());
    }
    Ok(())
}

fn temporary_path(destination: &Path) -> Result<std::path::PathBuf, String> {
    Ok(destination.with_file_name(format!(
        "{}.part",
        destination
            .file_name()
            .ok_or("KAR destination has no filename")?
            .to_string_lossy()
    )))
}

fn publish(
    temporary: &Path,
    destination: &Path,
    written: Result<(), String>,
) -> Result<kar::Summary, String> {
    if let Err(error) = written {
        let _ = fs::remove_file(temporary);
        return Err(error);
    }
    let summary = match kar::verify(temporary) {
        Ok(summary) => summary,
        Err(error) => {
            let _ = fs::remove_file(temporary);
            return Err(error);
        }
    };
    // A hard link publishes a fully written archive atomically without replacing
    // an existing destination, even if another writer won the race after preflight.
    if let Err(error) = fs::hard_link(temporary, destination) {
        let _ = fs::remove_file(temporary);
        return Err(error.to_string());
    }
    fs::remove_file(temporary).map_err(|error| error.to_string())?;
    Ok(summary)
}
