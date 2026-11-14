//! Downloads, local files and wrong files: verified, installed or refused, never deleted.

use super::{FIXTURE, Outcome, Path, RefCell, Request, fixture_digest, provision, temp};
#[cfg(test)]
use super::with_suffix;

#[test]
fn a_download_is_verified_then_installed_and_a_present_file_is_left_alone() {
    let dir = temp("download");
    let dest = dir.join("data").join("expert-profile.bin");
    let calls = RefCell::new(Vec::new());
    let mut fetch = |url: &str, part: &Path| {
        calls.borrow_mut().push(url.to_owned());
        std::fs::write(part, FIXTURE).map_err(|e| e.to_string())
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://one.test/p.bin", "https://two.test/p.bin"],
    };
    check_the_first_run_installs(&request, &mut fetch);
    check_the_second_run_fetches_nothing(&request, &mut fetch, &calls);
    let _ = std::fs::remove_dir_all(dir);
}

fn check_the_first_run_installs(
    request: &Request,
    fetch: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let dest = request.dest;
    let outcome = provision(request, fetch).unwrap();
    assert_eq!(
        outcome,
        Outcome::Installed {
            origin: "https://one.test/p.bin".into(),
            moved_aside: None
        }
    );
    assert_eq!(std::fs::read(dest).unwrap(), FIXTURE);
    assert!(
        !with_suffix(dest, ".part").exists(),
        "the staging file is gone"
    );
}

fn check_the_second_run_fetches_nothing(
    request: &Request,
    fetch: &mut impl FnMut(&str, &Path) -> Result<(), String>,
    calls: &RefCell<Vec<String>>,
) {
    // Second run: nothing is fetched.
    assert_eq!(provision(request, fetch).unwrap(), Outcome::AlreadyPresent);
    assert_eq!(calls.borrow().len(), 1);
}

#[test]
fn a_digest_mismatch_fails_closed_and_installs_nothing() {
    let dir = temp("mismatch");
    let dest = dir.join("expert-profile.bin");
    let mut fetch = |_: &str, part: &Path| {
        std::fs::write(part, b"an error page, not the table").map_err(|e| e.to_string())
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://one.test/p.bin", "https://two.test/p.bin"],
    };
    let error = provision(&request, &mut fetch).unwrap_err();
    assert!(
        error.contains("one.test")
            && error.contains("two.test")
            && error.contains("is not the expected"),
        "{error}"
    );
    assert!(
        error.contains("--expert-profile-file") && error.contains("--no-expert-tier"),
        "{error}"
    );
    assert!(!dest.exists() && !with_suffix(&dest, ".part").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_next_source_is_tried_when_one_fails() {
    let dir = temp("fallback");
    let dest = dir.join("expert-profile.bin");
    let mut fetch = |url: &str, part: &Path| {
        if url.contains("down") {
            Err("curl exited with 22".to_owned())
        } else {
            std::fs::write(part, FIXTURE).map_err(|e| e.to_string())
        }
    };
    let digest = fixture_digest();
    let request = Request {
        dest: &dest,
        expected: &digest,
        local: None,
        embedded: None,
        sources: &["https://down.test/p.bin", "https://up.test/p.bin"],
    };
    assert_eq!(
        provision(&request, &mut fetch).unwrap(),
        Outcome::Installed {
            origin: "https://up.test/p.bin".into(),
            moved_aside: None
        }
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_local_file_is_installed_offline_and_a_wrong_one_is_refused() {
    let dir = temp("local");
    let dest = dir.join("data").join("expert-profile.bin");
    let good = dir.join("good.bin");
    let bad = dir.join("bad.bin");
    std::fs::write(&good, FIXTURE).unwrap();
    std::fs::write(&bad, b"my own learned table").unwrap();
    let digest = fixture_digest();
    let mut never = |_: &str, _: &Path| -> Result<(), String> {
        panic!("offline: no download may be attempted")
    };
    check_wrong_local_file_is_refused(&dest, &bad, &digest, &mut never);
    check_good_local_file_installs(&dest, &good, &digest, &mut never);
    check_missing_local_file(&dir, &digest, &mut never);
    let _ = std::fs::remove_dir_all(dir);
}

fn check_good_local_file_installs(
    dest: &Path,
    good: &Path,
    digest: &str,
    never: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let outcome = provision(
        &Request {
            dest,
            expected: digest,
            local: Some(good),
            embedded: None,
            sources: &["https://x.test/p"],
        },
        never,
    )
    .unwrap();
    assert!(matches!(
        outcome,
        Outcome::Installed {
            moved_aside: None,
            ..
        }
    ));
    assert_eq!(std::fs::read(dest).unwrap(), FIXTURE);
}

fn check_wrong_local_file_is_refused(
    dest: &Path,
    bad: &Path,
    digest: &str,
    never: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let refused = provision(
        &Request {
            dest,
            expected: digest,
            local: Some(bad),
            embedded: None,
            sources: &["https://x.test/p"],
        },
        never,
    )
    .unwrap_err();
    assert!(
        refused.contains("only the pinned upstream table"),
        "{refused}"
    );
    assert!(!dest.exists());
}

fn check_missing_local_file(
    dir: &Path,
    digest: &str,
    never: &mut impl FnMut(&str, &Path) -> Result<(), String>,
) {
    let missing = provision(
        &Request {
            dest: &dir.join("other.bin"),
            expected: digest,
            local: Some(&dir.join("nope.bin")),
            embedded: None,
            sources: &[],
        },
        never,
    )
    .unwrap_err();
    assert!(missing.contains("--expert-profile-file"), "{missing}");
}

#[test]
fn a_wrong_file_in_the_way_is_moved_aside_never_deleted() {
    let dir = temp("aside");
    let dest = dir.join("expert-profile.bin");
    std::fs::write(&dest, b"learned by hand").unwrap();
    let mut fetch = |_: &str, part: &Path| std::fs::write(part, FIXTURE).map_err(|e| e.to_string());
    let digest = fixture_digest();
    let outcome = provision(
        &Request {
            dest: &dest,
            expected: &digest,
            local: None,
            embedded: None,
            sources: &["https://one.test/p.bin"],
        },
        &mut fetch,
    )
    .unwrap();
    let Outcome::Installed {
        moved_aside: Some(aside),
        ..
    } = outcome
    else {
        panic!("{outcome:?}")
    };
    assert_eq!(std::fs::read(&aside).unwrap(), b"learned by hand");
    assert_eq!(std::fs::read(&dest).unwrap(), FIXTURE);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_custom_digest_without_sources_asks_for_the_file() {
    let dir = temp("custom");
    let mut fetch = |_: &str, _: &Path| -> Result<(), String> { panic!("no sources") };
    let error = provision(
        &Request {
            dest: &dir.join("p.bin"),
            expected: &fixture_digest(),
            local: None,
            embedded: None,
            sources: &[],
        },
        &mut fetch,
    )
    .unwrap_err();
    assert!(error.contains("no download source"), "{error}");
    let _ = std::fs::remove_dir_all(dir);
}
