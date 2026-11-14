//! The MTP pack fetcher: the pinned or overridden revision, the HTTP client and the fetch of one pack.

use super::{
    BTreeMap, CONTENT_RANGE, Duration, Fetcher, HEADERS_ATTEMPTS, Inventory, Map, PINNED_REVISION, Path, RANGE, Result,
    Row, SHA256, StatusCode, USER_AGENT, Value, check_all_found, check_range, drop_foreign_file, fs, inventory_markdown,
    json_indent1, mtime_ns, repo_url, sha256_of, write_manifest,
};

impl Fetcher {
    /// The production configuration: the pinned revision, or `STRATA_MTP_REVISION`.
    pub fn from_env() -> Result<Self> {
        let revision = crate::env_settings::mtp_revision().unwrap_or_else(|| PINNED_REVISION.to_owned());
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
        let mtp = self.mtp_shards().await?;
        let mut rows = self.inventory_rows(&mtp).await?;
        let total: u64 = rows.iter().map(|r| r.bytes).sum();
        check_all_found(&rows, &mtp)?;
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
        let text = inventory_markdown(&rows, total);
        fs::write(out.join("mtp-inventory.md"), &text)?;
        print!("{text}");
        Ok(rows)
    }

    pub async fn fetch(&self, out: &Path, only: Option<&str>) -> Result<()> {
        let tensors_dir = out.join("tensors");
        let (rows, same) = self.fetch_rows(out).await?;
        fs::create_dir_all(&tensors_dir)?;
        let mut manifest = Vec::new();
        for row in &rows {
            if only.is_some_and(|o| !row.name.contains(o)) {
                continue;
            }
            let path = tensors_dir.join(format!("{}.bin", row.name));
            let want = self.wanted_hash(row);
            drop_foreign_file(&path, row, same, want.as_deref())?;
            let digest = self.download_verified(row, &path, want.as_deref()).await?;
            manifest.push((
                row,
                path.strip_prefix(out)?.to_string_lossy().into_owned(),
                digest,
            ));
        }
        write_manifest(out, &manifest)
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
