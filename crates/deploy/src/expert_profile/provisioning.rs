//! Digests, file states and the provisioning of the ranked expert table.

use super::{
    Digest, EMBEDDED, EMBEDDED_ORIGIN, FileState, MAX_BYTES, Outcome, PINNED_BYTES, PINNED_SHA256, Path, PathBuf,
    Profile, Request, RunConfig, Sha256, SystemTime, TierReport, UNIX_EPOCH, tier_report_with,
};

/// The embedded table when it is the one with digest `expected` (a profile that pins another digest gets `None`).
pub fn embedded_for(expected: &str) -> Option<&'static [u8]> {
    (sha256_hex(EMBEDDED) == expected).then_some(EMBEDDED)
}

/// `8f59b4aa...388975baf`, the form the docs use.
pub fn short_digest(digest: &str) -> String {
    if digest.len() > 20 {
        format!("{}...{}", &digest[..8], &digest[digest.len() - 9..])
    } else {
        digest.to_owned()
    }
}

/// The digest the profile requires: its own `expert_profile_sha256`, else the pinned upstream one.
pub fn expected_digest(profile: &Profile) -> &str {
    profile
        .expert_profile_sha256
        .as_deref()
        .unwrap_or(PINNED_SHA256)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn file_state(path: &Path, expected: &str) -> FileState {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else {
        return FileState::Absent;
    };
    let mut bytes = Vec::new();
    // One byte over the limit tells "too large" without reading a model-sized file into memory.
    if file.take(MAX_BYTES + 1).read_to_end(&mut bytes).is_err() {
        return FileState::Absent;
    }
    if bytes.len() as u64 > MAX_BYTES {
        return FileState::WrongDigest {
            actual: format!("(larger than {MAX_BYTES} bytes)"),
        };
    }
    let actual = sha256_hex(&bytes);
    if actual == expected {
        FileState::Valid
    } else {
        FileState::WrongDigest { actual }
    }
}

pub(super) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Verify the staged `part` file and move it into place atomically; a file that was in the way is renamed, not deleted.
pub(super) fn commit(part: &Path, dest: &Path, expected: &str) -> Result<Option<PathBuf>, String> {
    match file_state(part, expected) {
        FileState::Valid => {}
        FileState::Absent => return Err(format!("{} was not written", part.display())),
        FileState::WrongDigest { actual } => {
            let _ = std::fs::remove_file(part);
            return Err(format!("sha256 {actual} is not the expected {expected}"));
        }
    }
    let mut moved = None;
    if dest.exists() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let aside = with_suffix(dest, &format!(".rejected-{stamp}"));
        std::fs::rename(dest, &aside)
            .map_err(|e| format!("cannot move {} aside: {e}", dest.display()))?;
        moved = Some(aside);
    }
    // Same directory, so the rename is atomic: the engine never sees a half-written table.
    std::fs::rename(part, dest).map_err(|e| format!("cannot install {}: {e}", dest.display()))?;
    Ok(moved)
}

/// Put a file with the expected digest at `request.dest`, or fail with a message that says what to do.
///
/// Order: `local` (explicit), the `embedded` bytes, then the download sources.
///
/// `fetch(url, part)` downloads one URL to `part` (the caller picks the tool; tests pass a fake). A source that fails
/// or returns another digest is skipped; when none works the error names every failure and the two ways out
/// (`--expert-profile-file PATH`, `--no-expert-tier`). Nothing unverified is ever left at `dest`.
pub fn provision(
    request: &Request,
    fetch: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Outcome, String> {
    if file_state(request.dest, request.expected) == FileState::Valid {
        return Ok(Outcome::AlreadyPresent);
    }
    if let Some(parent) = request.dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let part = with_suffix(request.dest, ".part");
    let _ = std::fs::remove_file(&part);
    if let Some(local) = request.local {
        return install_local(request, local, &part);
    }
    let mut failures = Vec::new();
    if let Some(outcome) = install_embedded(request, &part, &mut failures) {
        return Ok(outcome);
    }
    if request.sources.is_empty() {
        return Err(no_source_error(request, &failures));
    }
    download_sources(request, fetch, &part, failures)
}

/// `--expert-profile-file`: copy the file given by the operator, which must be the pinned table.
fn install_local(request: &Request, local: &Path, part: &Path) -> Result<Outcome, String> {
    let size = std::fs::metadata(local)
        .map_err(|e| format!("--expert-profile-file {}: {e}", local.display()))?
        .len();
    if size > MAX_BYTES {
        return Err(format!(
            "--expert-profile-file {} has {size} bytes; the expert profile is {PINNED_BYTES}",
            local.display()
        ));
    }
    std::fs::copy(local, part).map_err(|e| format!("cannot copy {}: {e}", local.display()))?;
    let moved_aside = commit(part, request.dest, request.expected).map_err(|e| {
        format!(
            concat!(
                "--expert-profile-file {}: {e}; only the pinned upstream table is accepted ",
                "(a table of your own needs a profile with its own expert_profile_sha256 and a quality gate)"
            ),
            local.display(),
            e = e
        )
    })?;
    Ok(Outcome::Installed {
        origin: local.display().to_string(),
        moved_aside,
    })
}

/// The table embedded in this binary; `None` (with the reason in `failures`) when there is none or it does not install.
fn install_embedded(request: &Request, part: &Path, failures: &mut Vec<String>) -> Option<Outcome> {
    let bytes = request.embedded?;
    let result = std::fs::write(part, bytes)
        .map_err(|e| format!("cannot write {}: {e}", part.display()))
        .and_then(|()| commit(part, request.dest, request.expected));
    match result {
        Ok(moved_aside) => Some(Outcome::Installed {
            origin: EMBEDDED_ORIGIN.to_owned(),
            moved_aside,
        }),
        Err(message) => {
            let _ = std::fs::remove_file(part);
            failures.push(format!("{EMBEDDED_ORIGIN}: {message}"));
            None
        }
    }
}

fn no_source_error(request: &Request, failures: &[String]) -> String {
    format!(
        "no download source is known for sha256 {}{}; copy the file to {} or pass --expert-profile-file PATH",
        request.expected,
        if failures.is_empty() {
            String::new()
        } else {
            format!(" ({})", failures.join("; "))
        },
        request.dest.display()
    )
}

/// Try the sources in order; the first that downloads and verifies is installed.
fn download_sources(
    request: &Request,
    mut fetch: impl FnMut(&str, &Path) -> Result<(), String>,
    part: &Path,
    mut failures: Vec<String>,
) -> Result<Outcome, String> {
    for url in request.sources {
        let result = fetch(url, part).and_then(|()| commit(part, request.dest, request.expected));
        match result {
            Ok(moved_aside) => {
                return Ok(Outcome::Installed {
                    origin: (*url).to_owned(),
                    moved_aside,
                });
            }
            Err(message) => {
                let _ = std::fs::remove_file(part);
                failures.push(format!("{url}: {message}"));
            }
        }
    }
    Err(format!(
        "the expert profile (sha256 {}) could not be obtained:\n  {}\nnothing was installed. \
         Offline or behind a proxy: download {} on another machine, copy it here and pass --expert-profile-file PATH; \
         to run without the ranked VRAM expert tier (slower), pass --no-expert-tier",
        short_digest(request.expected),
        failures.join("\n  "),
        request.sources[0]
    ))
}

impl TierReport {
    /// One line for the operator; OFF lines start with a capitalised warning so they stand out in a log.
    pub fn line(&self) -> String {
        if self.on {
            format!(
                "expert tier ON  ({} sha256 {}{})",
                self.path.as_deref().unwrap_or("?"),
                self.sha256.as_deref().map_or("?".to_owned(), short_digest),
                if self.sha256.as_deref() == Some(PINNED_SHA256) {
                    ", the pinned upstream table"
                } else {
                    ", this profile's own digest"
                }
            )
        } else {
            format!(
                "WARNING expert tier OFF: {} (ranked VRAM expert slots are not used; decode is much slower)",
                self.reason
            )
        }
    }
}

impl FileState {
    /// From a digest observed elsewhere (the WSL bridge runs `sha256sum` in the distribution): `None` = no such file.
    pub fn from_digest(observed: Option<&str>, expected: &str) -> FileState {
        match observed {
            None => FileState::Absent,
            Some(actual) if actual == expected => FileState::Valid,
            Some(actual) => FileState::WrongDigest {
                actual: actual.to_owned(),
            },
        }
    }
}

/// The tier state of `config`, judged from the files on disk (a 192 KiB hash; no engine, no GPU).
pub fn tier_report(config: &RunConfig, assets: &Path) -> TierReport {
    let expected = expected_digest(&config.profile).to_owned();
    match &config.profile.expert_profile {
        Some(relative) => {
            let path = assets.join(relative);
            tier_report_with(config, &path.display().to_string(), || {
                file_state(&path, &expected)
            })
        }
        None => tier_report_with(config, "", || FileState::Absent),
    }
}
