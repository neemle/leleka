//! The command line of `tools mtp-fetch`: parses `inventory`, `fetch` and `verify` with their `--out`, `--only`,
//! `--repo` and `--sha256-file` flags, builds the fetcher for them and returns the exit code. Also the file
//! modification time in nanoseconds, which the fetcher uses to recognise an unchanged file.

use super::{BAD, Fetcher, Path, PathBuf, Result, fs};

#[cfg(unix)]
pub(super) fn mtime_ns(metadata: &fs::Metadata) -> i128 {
    use std::os::unix::fs::MetadataExt;
    i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())
}

#[cfg(not(unix))]
pub(super) fn mtime_ns(metadata: &fs::Metadata) -> i128 {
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
    let out = PathBuf::from(flag_value(rest, "--out")?.ok_or("--out is required")?);
    let mut fetcher = build_fetcher(rest)?;
    run_command(command, &mut fetcher, &out, rest).await
}

/// The fetcher of the `--repo` mirror (or the production one), with the `--sha256-file` table when given.
fn build_fetcher(rest: &[String]) -> Result<Fetcher> {
    let mut fetcher = match flag_value(rest, "--repo")? {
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
    if let Some(path) = flag_value(rest, "--sha256-file")? {
        fetcher = fetcher.with_hashes(serde_json::from_slice(&fs::read(path)?)?);
    }
    Ok(fetcher)
}

/// The value after `name` in `rest`, `None` when the flag is absent.
fn flag_value<'a>(rest: &'a [String], name: &str) -> Result<Option<&'a str>> {
    match rest.iter().position(|a| a == name) {
        None => Ok(None),
        Some(at) => rest
            .get(at + 1)
            .map(|v| Some(v.as_str()))
            .ok_or_else(|| format!("{name} needs a value").into()),
    }
}

async fn run_command(
    command: &str,
    fetcher: &mut Fetcher,
    out: &Path,
    rest: &[String],
) -> Result<i32> {
    match command {
        "verify" => {
            let bad = fetcher.verify(out);
            for name in &bad {
                crate::elog!("MTP tensor missing or corrupt: {name}");
            }
            Ok(if bad.is_empty() { 0 } else { BAD })
        }
        "inventory" => {
            fetcher.resolve_repo().await;
            fetcher.inventory(out).await?;
            Ok(0)
        }
        "fetch" => {
            fetcher.resolve_repo().await;
            fetcher.fetch(out, flag_value(rest, "--only")?).await?;
            Ok(0)
        }
        other => Err(format!("unknown mtp-fetch command {other}").into()),
    }
}
