//! The `manifest.json` of a directory of expert weight files: what each file holds and its digest.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Deserialize)]
pub(super) struct Manifest {
    #[serde(default)]
    pub(super) model: String,
    pub(super) files: Vec<ManifestFile>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ManifestFile {
    pub(super) name: String,
    pub(super) experts: u64,
    pub(super) rows: u64,
    pub(super) cols: u64,
    pub(super) bytes: u64,
    pub(super) sha256: String,
}

impl Manifest {
    pub(super) fn read(directory: &Path) -> Result<Self, String> {
        let path = directory.join("manifest.json");
        let text = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        serde_json::from_slice(&text).map_err(|error| format!("{}: {error}", path.display()))
    }
}

/// Every file has its declared length and digest; checked on all cores, one file at a time each.
pub(super) fn verify(directory: &Path, files: &[ManifestFile]) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let worker = || -> Result<(), String> {
        while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (bytes, digest) = digest_of(&directory.join(&file.name)).map_err(|e| format!("{}: {e}", file.name))?;
            if bytes != file.bytes || !digest.eq_ignore_ascii_case(&file.sha256) {
                return Err(format!("{}: length or sha256 differs from the manifest", file.name));
            }
        }
        Ok(())
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(files.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads).map(|_| scope.spawn(worker)).collect();
        handles.into_iter().try_for_each(|handle| handle.join().map_err(|_| "digest worker panicked".to_owned())?)
    })
}

fn digest_of(path: &Path) -> io::Result<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut chunk = vec![0u8; 1 << 20];
    let mut bytes = 0u64;
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hash.update(&chunk[..read]);
        bytes += read as u64;
    }
    Ok((bytes, hash.finalize().iter().map(|b| format!("{b:02x}")).collect()))
}
