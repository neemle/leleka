//! Moved out of the parent module by STRA-338: fn fetch_one, fn preflight_space, fn require_space, fn available_bytes, fn available_bytes, fn verify_one ....

#[allow(unused_imports)]
use super::*;

pub(super) async fn fetch_one(
    client: &Client,
    file: &ModelFile,
    output: &Path,
    hub_token: Option<&str>,
) -> Result<()> {
    let destination = output.join(&file.name);
    reject_symlink(&destination).await?;
    match fs::metadata(&destination).await {
        Ok(_) => {
            verify_one(file, &destination).await?;
            crate::elog!("already verified {}", destination.display());
            return Ok(());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let partial = part_path(&destination);
    reject_symlink(&partial).await?;
    let mut offset = match fs::metadata(&partial).await {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => 0,
        Err(error) => return Err(error.into()),
    };
    if offset > file.size {
        return Err(format!("partial file is larger than manifest size: {}", file.name).into());
    }
    if offset == file.size {
        verify_one(file, &partial).await?;
        fs::rename(&partial, &destination).await?;
        return Ok(());
    }
    let request = model_request(client, file, offset, hub_token)?;
    let mut response = request.send().await?.error_for_status()?;
    match response.status() {
        StatusCode::PARTIAL_CONTENT => {
            let expected = format!("bytes {offset}-{}/{}", file.size - 1, file.size);
            let actual = response
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|value| value.to_str().ok());
            if actual != Some(expected.as_str()) {
                return Err(
                    format!("unexpected Content-Range for {}: {actual:?}", file.name).into(),
                );
            }
        }
        StatusCode::OK => offset = 0,
        status => return Err(format!("unexpected HTTP {status} for {}", file.name).into()),
    }
    require_space(
        destination
            .parent()
            .ok_or("model destination has no parent")?,
        file.size - offset,
    )?;
    let mut hasher = Sha256::new();
    if offset > 0 {
        let (size, prefix_hash) = hash_file(&partial).await?;
        if size != offset {
            return Err("partial file changed during resume".into());
        }
        hasher = prefix_hash;
    }
    let mut writer = OpenOptions::new()
        .create(true)
        .write(true)
        .append(offset > 0)
        .truncate(offset == 0)
        .open(&partial)
        .await?;
    let mut received = offset;
    let mut progress_at = tokio::time::Instant::now();
    crate::elog!("fetching {}: {received}/{} bytes", file.name, file.size);
    while let Some(chunk) = response.chunk().await? {
        received = received
            .checked_add(chunk.len() as u64)
            .ok_or("download length overflow")?;
        if received > file.size {
            return Err(format!("download exceeded manifest size: {}", file.name).into());
        }
        writer.write_all(&chunk).await?;
        hasher.update(&chunk);
        if progress_at.elapsed() >= Duration::from_secs(10) {
            crate::elog!(
                "fetching {}: {received}/{} bytes ({:.1}%)",
                file.name,
                file.size,
                received as f64 * 100.0 / file.size as f64
            );
            progress_at = tokio::time::Instant::now();
        }
    }
    writer.flush().await?;
    writer.sync_all().await?;
    drop(writer);
    if received != file.size {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "incomplete download for {}: {received}/{}",
                file.name, file.size
            ),
        )
        .into());
    }
    let digest = hex::encode(hasher.finalize());
    if !digest.eq_ignore_ascii_case(&file.sha256) {
        fs::remove_file(&partial).await?;
        return Err(format!("SHA-256 mismatch for {}", file.name).into());
    }
    fs::rename(&partial, &destination).await?;
    crate::elog!("downloaded {}", destination.display());
    Ok(())
}

/// The size of the partial download at `partial`, 0 when there is none.
async fn partial_size(partial: &Path) -> Result<u64> {
    reject_symlink(partial).await?;
    match fs::metadata(partial).await {
        Ok(metadata) => Ok(metadata.len()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error.into()),
    }
}

/// The bytes still to download for `entry`: none when the file is complete, the rest when a partial file exists.
async fn remaining_bytes(entry: &ModelFile, destination: &Path) -> Result<u64> {
    match fs::metadata(destination).await {
        Ok(metadata) if metadata.len() == entry.size => Ok(0),
        Ok(_) => Err(format!("existing model file has unexpected size: {}", entry.name).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let offset = partial_size(&part_path(destination)).await?;
            Ok(entry
                .size
                .checked_sub(offset)
                .ok_or("partial file exceeds manifest size")?)
        }
        Err(error) => Err(error.into()),
    }
}

pub(super) async fn preflight_space(manifest: &Manifest, output: &Path) -> Result<()> {
    let mut needed = 0u64;
    for entry in &manifest.files {
        let destination = output.join(&entry.name);
        reject_symlink(&destination).await?;
        let remaining = remaining_bytes(entry, &destination).await?;
        needed = needed
            .checked_add(remaining)
            .ok_or("model disk-space requirement overflow")?;
    }
    require_space(output, needed)
}

pub(crate) fn require_space(directory: &Path, needed: u64) -> Result<()> {
    let available = available_bytes(directory)?;
    if available < needed {
        return Err(format!(
            "insufficient disk space: need {needed} additional bytes, have {available} available bytes in {}",
            directory.display()
        ).into());
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn available_bytes(directory: &Path) -> io::Result<u64> {
    use std::{mem::MaybeUninit, os::unix::ffi::OsStrExt};
    let path = CString::new(directory.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "directory contains NUL"))?;
    let mut stats = MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: path is NUL-terminated and stats points to writable statvfs storage.
    if unsafe { libc::statvfs(path.as_ptr(), stats.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful statvfs call initialized every field of stats.
    let stats = unsafe { stats.assume_init() };
    // statvfs counters have different widths on macOS and Linux. Widen both
    // before multiplying, then check the byte count at the public u64 bound.
    u64::try_from(u128::from(stats.f_bavail) * u128::from(stats.f_frsize))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "available space overflow"))
}

#[cfg(not(unix))]
pub(super) fn available_bytes(_directory: &Path) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "model fetch needs a Unix filesystem",
    ))
}

pub(super) async fn verify_one(file: &ModelFile, path: &Path) -> Result<()> {
    reject_symlink(path).await?;
    let (size, hasher) = hash_file(path).await?;
    if size != file.size || !hex::encode(hasher.finalize()).eq_ignore_ascii_case(&file.sha256) {
        return Err(format!(
            "model file failed size/SHA-256 verification: {}",
            path.display()
        )
        .into());
    }
    Ok(())
}

pub(super) async fn hash_file(path: &Path) -> Result<(u64, Sha256)> {
    let mut reader = File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut size = 0u64;
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            break;
        }
        size = size
            .checked_add(read as u64)
            .ok_or("file length overflow")?;
        hasher.update(&buffer[..read]);
    }
    Ok((size, hasher))
}

pub(super) async fn reject_symlink(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path).await {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(format!("refusing symlink: {}", path.display()).into())
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn part_path(destination: &Path) -> PathBuf {
    destination.with_file_name(format!(
        "{}.part",
        destination.file_name().unwrap().to_string_lossy()
    ))
}
