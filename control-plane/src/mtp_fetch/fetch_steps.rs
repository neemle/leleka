//! The stages of `Fetcher::fetch`: the rows, the stale files, the download of one tensor and the manifest.

use super::{CHUNK, Fetcher, ManifestRow, OpenOptions, Path, Result, Row, Value, Write, fs, json_indent1, sha256_of};

/// A tensor of the stored inventory, as `mtp-inventory.json` lists it.
fn stored_row(t: &Value) -> Result<Row> {
    Ok(Row {
        name: t["name"].as_str().ok_or("name")?.to_owned(),
        shard: t["shard"].as_str().ok_or("shard")?.to_owned(),
        dtype: t["dtype"].as_str().unwrap_or_default().to_owned(),
        shape: t["shape"]
            .as_array()
            .map(|s| s.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default(),
        start: t["start"].as_u64().ok_or("start")?,
        end: t["end"].as_u64().ok_or("end")?,
        bytes: t["bytes"].as_u64().ok_or("bytes")?,
    })
}

impl Fetcher {
    /// The rows to fetch, and whether the stored inventory was read from this repository and revision.
    ///
    /// The byte ranges belong to one revision: an inventory read from another repository or revision is read again,
    /// and a tensor fetched from there is not resumed - it is kept only when it is the pinned revision's (sha256).
    pub(super) async fn fetch_rows(&self, out: &Path) -> Result<(Vec<Row>, bool)> {
        let stored: Option<Value> = fs::read(out.join("mtp-inventory.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        let same = stored
            .as_ref()
            .is_some_and(|inv| inv["repo"].as_str() == Some(self.repo.as_str()));
        let rows: Vec<Row> = match (&stored, same) {
            (Some(inv), true) => inv["tensors"]
                .as_array()
                .ok_or("inventory has no tensors")?
                .iter()
                .map(stored_row)
                .collect::<Result<_>>()?,
            _ => self.inventory(out).await?,
        };
        Ok((rows, same))
    }

    /// The checkpoint's SHA-256 of a tensor, known only for the pinned revision.
    pub(super) fn wanted_hash(&self, row: &Row) -> Option<String> {
        if self.pinned() {
            self.sha256.get(&row.name).cloned()
        } else {
            None
        }
    }

    /// Fetch one tensor into `path` (resuming a partial file) until it matches `want`; returns its SHA-256.
    pub(super) async fn download_verified(
        &self,
        row: &Row,
        path: &Path,
        want: Option<&str>,
    ) -> Result<String> {
        let mut digest = String::new();
        for attempt in 0..2 {
            self.download_tensor(row, path).await?;
            digest = sha256_of(path)?;
            if want.is_none() || want == Some(digest.as_str()) {
                break;
            }
            fs::remove_file(path)?; // wrong bytes (#327): the whole tensor again, once
            if attempt > 0 {
                return Err(wrong_data_message(row, &digest, want).into());
            }
            crate::elog!(
                "{}: wrong bytes (sha256 {}...), fetching it again",
                row.name,
                &digest[..12]
            );
        }
        Ok(digest)
    }

    /// Append the missing bytes of the tensor to `path` and check the size.
    async fn download_tensor(&self, row: &Row, path: &Path) -> Result<()> {
        let mut have = fs::metadata(path).map_or(0, |m| m.len());
        if have > row.bytes {
            fs::remove_file(path)?;
            have = 0;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        let mut position = row.start + have;
        while position <= row.end {
            let end = (position + CHUNK - 1).min(row.end);
            let data = self
                .get(
                    &format!("{}{}", self.repo, row.shard),
                    Some((position, end)),
                )
                .await?;
            file.write_all(&data)?;
            position = end + 1;
            crate::elog!("{} {:.0}%", row.name, percent_done(row, position));
        }
        file.sync_all()?;
        drop(file);
        let size = fs::metadata(path)?.len();
        if size != row.bytes {
            return Err(format!("{}: size {size} != {}", path.display(), row.bytes).into());
        }
        Ok(())
    }
}

/// Remove a tensor left by another revision unless it is the pinned revision's (size and sha256).
pub(super) fn drop_foreign_file(
    path: &Path,
    row: &Row,
    same: bool,
    want: Option<&str>,
) -> Result<()> {
    if path.exists()
        && !same
        && (want.is_none()
            || fs::metadata(path)?.len() != row.bytes
            || Some(sha256_of(path)?.as_str()) != want)
    {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// `mtp-manifest.json`: the fetched tensors with their file names and hashes.
pub(super) fn write_manifest(out: &Path, manifest: &[(&Row, String, String)]) -> Result<()> {
    let rows: Vec<ManifestRow> = manifest
        .iter()
        .map(|(row, file, sha)| ManifestRow {
            row,
            file: file.clone(),
            sha256: sha.clone(),
        })
        .collect();
    fs::write(out.join("mtp-manifest.json"), json_indent1(&rows)?)?;
    Ok(())
}

/// The refusal for a tensor whose bytes still do not match the checkpoint after the second fetch.
fn wrong_data_message(row: &Row, digest: &str, want: Option<&str>) -> String {
    format!(
        concat!(
            "{}: sha256 {} is not the checkpoint's {} - the download source sends wrong data ",
            "(a mirror that ignores Range requests?)"
        ),
        row.name,
        digest,
        want.unwrap_or_default()
    )
}

/// How much of the tensor lies before `position`, in percent.
fn percent_done(row: &Row, position: u64) -> f64 {
    100.0 * (position - row.start) as f64 / row.bytes as f64
}
