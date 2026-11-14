//! The pinned numbers and the table embedded in the binary: installed offline before any download.

use super::{
    EMBEDDED, EMBEDDED_ORIGIN, FIXTURE, FileState, MAX_BYTES, Outcome, PINNED_BYTES, PINNED_SHA256, Path, Request,
    SOURCES, UPSTREAM_COMMIT, embedded_for, file_state, fixture_digest, provision, sha256_hex, short_digest, temp,
};
#[cfg(test)]
use super::with_suffix;

#[test]
fn the_pinned_numbers_are_consistent() {
    assert_eq!(PINNED_SHA256.len(), 64);
    assert_eq!(PINNED_BYTES, 24 + 4 * 24_576 + 4 * 48 * 512);
    assert!(SOURCES.iter().all(|url| url.starts_with("https://")));
    assert!(SOURCES[0].contains(UPSTREAM_COMMIT) && SOURCES[1].contains(UPSTREAM_COMMIT));
    assert_eq!(short_digest(PINNED_SHA256), "8f59b4aa...388975baf");
    assert_eq!(crate::plan::EXPERT_PROFILE_SHA256, PINNED_SHA256);
}

#[test]
fn a_file_is_absent_valid_or_wrong() {
    let dir = temp("state");
    let path = dir.join("p.bin");
    assert_eq!(file_state(&path, &fixture_digest()), FileState::Absent);
    std::fs::write(&path, FIXTURE).unwrap();
    assert_eq!(file_state(&path, &fixture_digest()), FileState::Valid);
    assert!(
        matches!(file_state(&path, PINNED_SHA256), FileState::WrongDigest { actual } if actual == fixture_digest())
    );
    std::fs::write(&path, vec![0u8; (MAX_BYTES + 5) as usize]).unwrap();
    assert!(matches!(
        file_state(&path, PINNED_SHA256),
        FileState::WrongDigest { .. }
    ));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_embedded_table_is_the_pinned_upstream_file() {
    assert_eq!(EMBEDDED.len() as u64, PINNED_BYTES);
    assert_eq!(sha256_hex(EMBEDDED), PINNED_SHA256);
    assert_eq!(&EMBEDDED[..4], b"STRP");
    assert!(embedded_for(PINNED_SHA256).is_some());
    assert!(embedded_for(&fixture_digest()).is_none());
}

#[test]
fn the_embedded_table_is_installed_offline_before_any_download() {
    let dir = temp("embedded");
    let dest = dir.join("data").join("expert-profile.bin");
    let mut never = |_: &str, _: &Path| -> Result<(), String> {
        panic!("offline: the embedded table must be used before any download")
    };
    let request = Request {
        dest: &dest,
        expected: PINNED_SHA256,
        local: None,
        embedded: embedded_for(PINNED_SHA256),
        sources: &SOURCES,
    };
    assert_eq!(
        provision(&request, &mut never).unwrap(),
        Outcome::Installed {
            origin: EMBEDDED_ORIGIN.into(),
            moved_aside: None
        }
    );
    assert_eq!(file_state(&dest, PINNED_SHA256), FileState::Valid);
    assert!(!with_suffix(&dest, ".part").exists());
    assert_eq!(
        provision(&request, &mut never).unwrap(),
        Outcome::AlreadyPresent
    );
    check_explicit_file_wins_over_the_embedded_table(&dir, &request, &mut never);
    let _ = std::fs::remove_dir_all(dir);
}

fn check_explicit_file_wins_over_the_embedded_table(
    dir: &Path,
    request: &Request,
    never: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let other = dir.join("other.bin");
    std::fs::write(&other, EMBEDDED).unwrap();
    let second = dir.join("second").join("p.bin");
    let outcome = provision(
        &Request {
            dest: &second,
            local: Some(&other),
            ..*request
        },
        never,
    )
    .unwrap();
    assert!(matches!(outcome, Outcome::Installed { origin, .. } if origin.ends_with("other.bin")));
}

#[test]
fn an_embedded_table_that_fails_its_digest_falls_back_to_the_download() {
    let dir = temp("embedded-bad");
    let dest = dir.join("expert-profile.bin");
    let digest = fixture_digest();
    let mut fetch = |_: &str, part: &Path| std::fs::write(part, FIXTURE).map_err(|e| e.to_string());
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: Some(b"corrupted copy"),
        sources: &["https://one.test/p.bin"],
    };
    assert_eq!(
        provision(&request, &mut fetch).unwrap(),
        Outcome::Installed {
            origin: "https://one.test/p.bin".into(),
            moved_aside: None
        }
    );
    check_without_a_source_the_failure_names_the_embedded_table(&request, &mut fetch);
    let _ = std::fs::remove_dir_all(dir);
}

fn check_without_a_source_the_failure_names_the_embedded_table(
    request: &Request,
    fetch: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let _ = std::fs::remove_file(request.dest);
    let error = provision(
        &Request {
            sources: &[],
            ..*request
        },
        fetch,
    )
    .unwrap_err();
    assert!(
        error.contains("embedded") && error.contains("is not the expected"),
        "{error}"
    );
}

/// Live check of the pinned sources (needs network and curl): `cargo test -p leleka-deploy -- --ignored
/// pinned_sources`.
#[test]
#[ignore = "network"]
fn pinned_sources_serve_the_pinned_table() {
    let dir = temp("live");
    for url in SOURCES.iter().take(2) {
        let out = dir.join("p.bin");
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--proto", "=https", "--max-time", "60", "-o"])
            .arg(&out)
            .arg(url)
            .status()
            .unwrap();
        assert!(status.success(), "{url}");
        assert_eq!(file_state(&out, PINNED_SHA256), FileState::Valid, "{url}");
        assert_eq!(std::fs::metadata(&out).unwrap().len(), PINNED_BYTES);
    }
    let _ = std::fs::remove_dir_all(dir);
}
