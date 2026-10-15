//! `tools/mtp_fetch.py`: the MTP block of the BF16 checkpoint without the checkpoint.
//!
//! The GSQ-RCO GGUF ships no MTP head; the BF16 checkpoint (Qwen/Qwen3.8-Flash-Next, 131 shards) has 31 `mtp.*`
//! tensors scattered over 28 shards. Safetensors puts a JSON header (name -> dtype, shape, byte range) at the start of
//! each shard, so HTTP range requests read the headers and then only the MTP tensors.
//!
//! * `inventory --out DIR`: headers only; writes `mtp-inventory.json` and `.md`.
//! * `fetch --out DIR [--only SUBSTR]`: the tensors themselves, resumable; one raw file per tensor plus
//!   `mtp-manifest.json`.
//! * `verify --out DIR`: the fetched tensors against SHA-256 (exit 3: some are missing or wrong).
//!
//! #327: a mirror or proxy that ignores the Range header answers 200 with the whole shard, and a proxy may cut that to
//! the requested length, so neither the size nor a hash of what was downloaded catches it. A range read therefore needs
//! a 206 whose Content-Range is the range asked for, and every tensor of the pinned revision is checked against the
//! SHA-256 table below.
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use reqwest::{
    Client, StatusCode,
    header::{CONTENT_RANGE, RANGE, USER_AGENT},
};
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// A fixed commit of the checkpoint (its `sha` on 2026-09-30), so every install reads the same tensors;
/// `STRATA_MTP_REVISION` overrides it (e.g. `main`).
pub const PINNED_REVISION: &str = "de4b8e4d43b917e7706784d8bb445c9af86a3540";
/// `verify`'s exit code: a tensor is missing or corrupt.
pub const BAD: i32 = 3;
const CHUNK: u64 = 64 << 20;
const HEADERS_ATTEMPTS: u32 = 4;

/// SHA-256 of every MTP tensor's bytes at [`PINNED_REVISION`] (verbatim from `mtp_fetch.py`).
pub const SHA256: &[(&str, &str)] = &[
    (
        "mtp.fc_embedding.weight",
        "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751",
    ),
    (
        "mtp.fc_hidden.weight",
        "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96",
    ),
    (
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947",
    ),
    (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5",
    ),
    (
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5",
    ),
    (
        "mtp.layers.0.mlp.experts.down_proj",
        "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0",
    ),
    (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5",
    ),
    (
        "mtp.layers.0.mlp.gate.weight",
        "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c",
    ),
    (
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156",
    ),
    (
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1",
    ),
    (
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94",
    ),
    (
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859",
    ),
    (
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54",
    ),
    (
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6",
    ),
    (
        "mtp.layers.0.self_attn.k_norm.weight",
        "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd",
    ),
    (
        "mtp.layers.0.self_attn.k_proj.weight",
        "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38",
    ),
    (
        "mtp.layers.0.self_attn.o_proj.weight",
        "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219",
    ),
    (
        "mtp.layers.0.self_attn.q_norm.weight",
        "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef",
    ),
    (
        "mtp.layers.0.self_attn.q_proj.weight",
        "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d",
    ),
    (
        "mtp.layers.0.self_attn.v_proj.weight",
        "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41",
    ),
    (
        "mtp.pre_fc_norm_embedding.weight",
        "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86",
    ),
    (
        "mtp.pre_fc_norm_hidden.weight",
        "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d",
    ),
];

fn repo_url(revision: &str) -> String {
    format!("https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/{revision}/")
}

/// One MTP tensor of the checkpoint: where its bytes are in which shard.
#[derive(Serialize, Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    pub shard: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
    pub bytes: u64,
}

#[derive(Serialize)]
struct Inventory<'a> {
    repo: &'a str,
    total_bytes: u64,
    tensors: &'a [Row],
}

#[derive(Serialize)]
struct ManifestRow<'a> {
    #[serde(flatten)]
    row: &'a Row,
    file: String,
    sha256: String,
}

/// Python's `json.dump(..., indent=1)`.
fn json_indent1<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    value.serialize(&mut serializer)?;
    Ok(out)
}

pub struct Fetcher {
    client: Client,
    /// Where the shards are read from (ends with `/`).
    repo: String,
    /// The revision the hashes belong to.
    pinned: String,
    sha256: BTreeMap<String, String>,
    backoff: fn(u32) -> Duration,
}

/// #327: a range read is only what was asked for when the server says so: 206 and `bytes START-END/...`.
pub fn check_range(status: u16, content_range: Option<&str>, start: u64, end: u64) -> Result<()> {
    if status != 206 {
        return Err(format!(
            "range request not honoured: HTTP {status} instead of 206 (a mirror or proxy that ignores the Range header sends the whole file)"
        )
        .into());
    }
    let want = format!("bytes {start}-{end}/");
    if !content_range.unwrap_or("").trim().starts_with(&want) {
        return Err(format!(
            "range request answered with Content-Range {content_range:?}, not {want}..."
        )
        .into());
    }
    Ok(())
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut file = File::open(path)?;
    let mut buffer = vec![0u8; 1 << 24];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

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

    async fn get_once(&self, url: &str, range: Option<(u64, u64)>) -> Result<Vec<u8>> {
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

    async fn shard_header(&self, shard: &str) -> Result<(u64, Map<String, Value>)> {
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

#[cfg(unix)]
fn mtime_ns(metadata: &fs::Metadata) -> i128 {
    use std::os::unix::fs::MetadataExt;
    i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())
}

#[cfg(not(unix))]
fn mtime_ns(metadata: &fs::Metadata) -> i128 {
    metadata
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as i128)
}

/// `strata-next tools mtp-fetch inventory|fetch|verify --out DIR [--only SUBSTR] [--repo URL] [--sha256-file FILE]`.
/// `--repo` points both the read and the pinned revision at a local mirror and `--sha256-file` (a JSON object of
/// name -> hex) replaces the pinned table; both exist for mirrors and for the differential harness. Returns the
/// process exit code.
pub async fn cli(args: &[String]) -> Result<i32> {
    let [command, rest @ ..] = args else {
        return Err(
            "usage: tools mtp-fetch inventory|fetch|verify --out DIR [--only SUBSTR]".into(),
        );
    };
    let value = |name: &str| -> Result<Option<&str>> {
        match rest.iter().position(|a| a == name) {
            None => Ok(None),
            Some(at) => rest
                .get(at + 1)
                .map(|v| Some(v.as_str()))
                .ok_or_else(|| format!("{name} needs a value").into()),
        }
    };
    let out = PathBuf::from(value("--out")?.ok_or("--out is required")?);
    let mut fetcher = match value("--repo")? {
        Some(repo) => {
            let repo = if repo.ends_with('/') {
                repo.to_owned()
            } else {
                format!("{repo}/")
            };
            Fetcher::new(repo.clone(), repo)?
        }
        None => Fetcher::from_env()?,
    };
    if let Some(path) = value("--sha256-file")? {
        fetcher = fetcher.with_hashes(serde_json::from_slice(&fs::read(path)?)?);
    }
    match command.as_str() {
        "verify" => {
            let bad = fetcher.verify(&out);
            for name in &bad {
                crate::elog!("MTP tensor missing or corrupt: {name}");
            }
            Ok(if bad.is_empty() { 0 } else { BAD })
        }
        "inventory" => {
            fetcher.resolve_repo().await;
            fetcher.inventory(&out).await?;
            Ok(0)
        }
        "fetch" => {
            fetcher.resolve_repo().await;
            fetcher.fetch(&out, value("--only")?).await?;
            Ok(0)
        }
        other => Err(format!("unknown mtp-fetch command {other}").into()),
    }
}
