//! The MTP pack fetcher: the pinned or overridden revision, the HTTP client and the fetch of one pack.

#[allow(unused_imports)]
use super::*;

impl Fetcher {
    /// The production configuration: the pinned revision, or `STRATA_MTP_REVISION`.
    pub fn from_env() -> Result<Self> {
        let revision = std::env::var("STRATA_MTP_REVISION")
            .ok()
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| PINNED_REVISION.to_owned());
        Self::new(repo_url(&revision), repo_url(PINNED_REVISION))
    }

    pub fn new(repo: String, pinned: String) -> Result<Self> {
        Ok(Self {
            client: crate::model::http_client()?,
            repo,
            pinned,
            sha256: SHA256
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            backoff: |attempt| Duration::from_secs(1 << attempt),
        })
    }

    /// Replace the SHA-256 table (local mirrors and tests).
    pub fn with_hashes(mut self, table: BTreeMap<String, String>) -> Self {
        self.sha256 = table;
        self
    }

    pub fn without_backoff(mut self) -> Self {
        self.backoff = |_| Duration::ZERO;
        self
    }

    pub fn repo(&self) -> &str {
        &self.repo
    }

    /// The tensors' hashes are the pinned revision's: they apply when this run reads that revision.
    pub fn pinned(&self) -> bool {
        self.repo == self.pinned
    }

    pub(super) async fn get_once(&self, url: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>> {
        let mut request = self.client.get(url).header(USER_AGENT, "strata-mtp-fetch");
        if let Some((start, end)) = range {
            request = request.header(RANGE, format!("bytes={start}-{end}"));
        }
        let response = request.send().await?;
        let status = response.status();
        match range {
            Some((start, end)) => {
                let content_range = response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                check_range(status.as_u16(), content_range.as_deref(), start, end)?;
            }
            None if !status.is_success() => {
                return Err(format!("HTTP {status} for {url}").into());
            }
            None => {}
        }
        let data = response.bytes().await?.to_vec();
        if let Some((start, end)) = range
            && data.len() as u64 != end - start + 1
        {
            return Err(format!("short range read: {} of {}", data.len(), end - start + 1).into());
        }
        Ok(data)
    }

    /// `get`: network errors are retried (4 attempts, 1 s, 2 s, 4 s apart), then surfaced.
    pub async fn get(&self, url: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>> {
        for attempt in 0..HEADERS_ATTEMPTS {
            match self.get_once(url, range).await {
                Ok(data) => return Ok(data),
                Err(error) if attempt + 1 == HEADERS_ATTEMPTS => return Err(error),
                Err(error) => {
                    tokio::time::sleep((self.backoff)(attempt)).await;
                    crate::elog!("retry {url}: {error}");
                }
            }
        }
        unreachable!("the last attempt returns")
    }

    /// The pinned revision's files, or the repository's current ones when that revision is gone (a 404 on its index).
    pub async fn resolve_repo(&mut self) {
        let url = format!("{}model.safetensors.index.json", self.repo);
        let head = self
            .client
            .head(&url)
            .header(USER_AGENT, "strata-mtp-fetch")
            .send()
            .await;
        if let Ok(response) = head
            && response.status() == StatusCode::NOT_FOUND
            && !self.repo.contains("/resolve/main/")
        {
            crate::elog!(
                "the checkpoint's pinned revision is gone: reading its current files (main)"
            );
            if let Some(at) = self.repo.rfind("/resolve/") {
                self.repo = format!("{}/resolve/main/", &self.repo[..at]);
            }
        }
    }

    pub(super) async fn shard_header(&self, shard: &str) -> Result<(u64, Map<String, Value>)> {
        let url = format!("{}{shard}", self.repo);
        let length: [u8; 8] = self
            .get(&url, Some((0, 7)))
            .await?
            .try_into()
            .map_err(|_| "short safetensors length prefix")?;
        let n = u64::from_le_bytes(length);
        let header = self.get(&url, Some((8, 8 + n - 1))).await?;
        match serde_json::from_slice(&header)? {
            Value::Object(map) => Ok((8 + n, map)),
            _ => Err("safetensors header is not an object".into()),
        }
    }

    pub async fn inventory(&self, out: &Path) -> Result<Vec<Row>> {
        let index: Value = serde_json::from_slice(
            &self
                .get(&format!("{}model.safetensors.index.json", self.repo), None)
                .await?,
        )?;
        let mtp: BTreeMap<String, String> = index["weight_map"]
            .as_object()
            .ok_or("index has no weight_map")?
            .iter()
            .filter(|(k, _)| k.starts_with("mtp."))
            .map(|(k, v)| {
                Ok((
                    k.clone(),
                    v.as_str().ok_or("shard name expected")?.to_owned(),
                ))
            })
            .collect::<Result<_>>()?;
        let mut rows = Vec::new();
        let mut total = 0u64;
        for shard in mtp.values().collect::<BTreeSet<_>>() {
            let (base, header) = self.shard_header(shard).await?;
            for (name, meta) in &header {
                if mtp.get(name) == Some(shard) {
                    let offsets = meta["data_offsets"]
                        .as_array()
                        .and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?)))
                        .ok_or("data_offsets must hold two numbers")?;
                    rows.push(Row {
                        name: name.clone(),
                        shard: shard.clone(),
                        dtype: meta["dtype"].as_str().unwrap_or_default().to_owned(),
                        shape: meta["shape"]
                            .as_array()
                            .map(|s| s.iter().filter_map(Value::as_u64).collect())
                            .unwrap_or_default(),
                        start: base + offsets.0,
                        end: base + offsets.1 - 1,
                        bytes: offsets.1 - offsets.0,
                    });
                    total += offsets.1 - offsets.0;
                }
            }
        }
        let found: BTreeSet<&String> = rows.iter().map(|r| &r.name).collect();
        let missing: Vec<&String> = mtp.keys().filter(|k| !found.contains(k)).collect();
        if !missing.is_empty() {
            return Err(format!(
                "tensors named in the index but absent from their shard headers: {missing:?}"
            )
            .into());
        }
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        fs::create_dir_all(out)?;
        fs::write(
            out.join("mtp-inventory.json"),
            json_indent1(&Inventory {
                repo: &self.repo,
                total_bytes: total,
                tensors: &rows,
            })?,
        )?;
        let mut lines = vec![
            "# MTP block in the BF16 checkpoint".to_owned(),
            String::new(),
            format!(
                "{} tensors, {:.3} GB, in {} shards.",
                rows.len(),
                total as f64 / 1e9,
                rows.iter().map(|r| &r.shard).collect::<BTreeSet<_>>().len()
            ),
            String::new(),
            "| tensor | dtype | shape | MB |".to_owned(),
            "|---|---|---|---:|".to_owned(),
        ];
        for r in &rows {
            lines.push(format!(
                "| `{}` | {} | {} | {:.1} |",
                r.name,
                r.dtype,
                r.shape
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("x"),
                r.bytes as f64 / 1e6
            ));
        }
        let text = lines.join("\n") + "\n";
        fs::write(out.join("mtp-inventory.md"), &text)?;
        print!("{text}");
        Ok(rows)
    }

    pub async fn fetch(&self, out: &Path, only: Option<&str>) -> Result<()> {
        let tensors_dir = out.join("tensors");
        let stored: Option<Value> = fs::read(out.join("mtp-inventory.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        // The byte ranges belong to one revision: an inventory read from another repository or revision is read again,
        // and a tensor fetched from there is not resumed - it is kept only when it is the pinned revision's (sha256).
        let same = stored
            .as_ref()
            .is_some_and(|inv| inv["repo"].as_str() == Some(self.repo.as_str()));
        let rows: Vec<Row> = match (&stored, same) {
            (Some(inv), true) => inv["tensors"]
                .as_array()
                .ok_or("inventory has no tensors")?
                .iter()
                .map(|t| {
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
                })
                .collect::<Result<_>>()?,
            _ => self.inventory(out).await?,
        };
        fs::create_dir_all(&tensors_dir)?;
        let mut manifest = Vec::new();
        for row in &rows {
            if only.is_some_and(|o| !row.name.contains(o)) {
                continue;
            }
            let path = tensors_dir.join(format!("{}.bin", row.name));
            let want = if self.pinned() {
                self.sha256.get(&row.name).cloned()
            } else {
                None
            };
            if path.exists()
                && !same
                && (want.is_none()
                    || fs::metadata(&path)?.len() != row.bytes
                    || Some(sha256_of(&path)?) != want)
            {
                fs::remove_file(&path)?;
            }
            let mut digest = String::new();
            for attempt in 0..2 {
                let mut have = fs::metadata(&path).map_or(0, |m| m.len());
                if have > row.bytes {
                    fs::remove_file(&path)?;
                    have = 0;
                }
                let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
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
                    crate::elog!(
                        "{} {:.0}%",
                        row.name,
                        100.0 * (position - row.start) as f64 / row.bytes as f64
                    );
                }
                file.sync_all()?;
                drop(file);
                let size = fs::metadata(&path)?.len();
                if size != row.bytes {
                    return Err(format!("{}: size {size} != {}", path.display(), row.bytes).into());
                }
                digest = sha256_of(&path)?;
                if want.is_none() || want.as_deref() == Some(digest.as_str()) {
                    break;
                }
                fs::remove_file(&path)?; // wrong bytes (#327): the whole tensor again, once
                if attempt > 0 {
                    return Err(format!(
                        "{}: sha256 {digest} is not the checkpoint's {} - the download source sends wrong data (a mirror that ignores Range requests?)",
                        row.name,
                        want.unwrap_or_default()
                    )
                    .into());
                }
                crate::elog!(
                    "{}: wrong bytes (sha256 {}...), fetching it again",
                    row.name,
                    &digest[..12]
                );
            }
            manifest.push((
                row,
                path.strip_prefix(out)?.to_string_lossy().into_owned(),
                digest,
            ));
        }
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

    /// #327: the fetched tensors against SHA-256 -> the names that are missing or wrong. Empty when they are right, or
    /// when there is nothing to check (no `tensors/`, or another revision is in use). A tensor's verdict is kept in
    /// `tensors/verified.json` by size and mtime, so a later run hashes only what changed.
    pub fn verify(&self, out: &Path) -> Vec<String> {
        let tensors_dir = out.join("tensors");
        if !self.pinned() || !tensors_dir.is_dir() {
            return Vec::new();
        }
        let stamp_path = tensors_dir.join("verified.json");
        let stamps: BTreeMap<String, Value> = fs::read(&stamp_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let (mut bad, mut good) = (Vec::new(), BTreeMap::new());
        for (name, want) in &self.sha256 {
            let path = tensors_dir.join(format!("{name}.bin"));
            let Ok(metadata) = fs::metadata(&path) else {
                bad.push(name.clone());
                continue;
            };
            let key = serde_json::json!([metadata.len(), mtime_ns(&metadata), want]);
            if stamps.get(name) != Some(&key) && sha256_of(&path).ok().as_deref() != Some(want) {
                bad.push(name.clone());
                continue;
            }
            good.insert(name.clone(), key);
        }
        if let Ok(bytes) = json_indent1(&good) {
            let _ = fs::write(&stamp_path, bytes);
        }
        bad
    }
}
