//! Small helpers of the MTP fetch: the Hugging Face URL of the pinned checkpoint revision, the check that a range
//! request was honoured (206 with the Content-Range asked for), the SHA-256 of a file, and JSON written with the
//! one-space indent of the Python tool.

use super::{Digest, File, Path, Read, Result, Serialize, Sha256};

pub(super) fn repo_url(revision: &str) -> String {
    format!("https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/{revision}/")
}

/// Python's `json.dump(..., indent=1)`.
pub(super) fn json_indent1<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    value.serialize(&mut serializer)?;
    Ok(out)
}

/// #327: a range read is only what was asked for when the server says so: 206 and `bytes START-END/...`.
pub fn check_range(status: u16, content_range: Option<&str>, start: u64, end: u64) -> Result<()> {
    if status != 206 {
        return Err(format!(
            "range request not honoured: HTTP {status} instead of 206 (a mirror or proxy that ignores the Range header \
            sends the whole file)"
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

pub(super) fn sha256_of(path: &Path) -> Result<String> {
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
