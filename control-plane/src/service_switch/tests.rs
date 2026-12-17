//! Unit tests of `service-switch`: explicit reconcile arguments with the exact journal digest, a strict catalog with
//! distinct profiles, refusal of ambiguous manager state, and fail-closed durable phases, locks and private inputs.

use super::*;
#[test]
fn reconciliation_requires_explicit_exact_digest_arguments() {
    let args = vec![
        "--catalog".into(),
        "/catalog".into(),
        "--state-dir".into(),
        "/state".into(),
        "--expected-journal-sha".into(),
        "a".repeat(64),
    ];
    assert!(reconcile_arguments(&args).is_ok());
    for digest in ["a".repeat(63), "A".repeat(64), "z".repeat(64)] {
        let mut bad = args.clone();
        bad[5] = digest;
        assert!(reconcile_arguments(&bad).is_err());
    }
    assert!(reconcile_arguments(&args[..5]).is_err());
    let mut duplicate = args.clone();
    duplicate.extend(args[..2].iter().cloned());
    assert!(reconcile_arguments(&duplicate).is_err());
}
fn strict_catalog_arguments() -> [String; 8] {
    ["--catalog", "/catalog", "--from", "a", "--to", "b", "--state-dir", "/state"].map(str::to_owned)
}

#[test]
fn explicit_distinct_profiles_and_strict_catalog() {
    assert!(arguments(&[]).is_err());
    let mut args = strict_catalog_arguments();
    assert!(arguments(&args).is_ok());
    assert!(
        arguments(&[
            args[0].clone(),
            args[1].clone(),
            args[4].clone(),
            args[5].clone(),
            args[6].clone(),
            args[7].clone()
        ])
        .is_ok()
    );
    args[5] = "a".into();
    assert!(arguments(&args).is_err());
    let unsupported_env_file = json!({
        "unit": "a", "config": "/a", "working_dir": "/a", "url": "http://127.0.0.1", "model": "a",
        "env_file": "/unsupported",
    });
    assert!(serde_json::from_value::<Profile>(unsupported_env_file).is_err());
}
#[test]
fn selection_refuses_ambiguous_or_unsettled_manager_state() {
    let running = json!({"manager":{"main_pid":42,"active_state":"active","sub_state":"running"}});
    let stopped = json!({"manager":{"main_pid":0,"active_state":"inactive","sub_state":"dead"}});
    assert_eq!(select_active(&[("a".into(), stopped.clone())]).unwrap(), None);
    assert_eq!(select_active(&[("a".into(), stopped), ("b".into(), running.clone())]).unwrap(), Some(("b".into(), 42)));
    assert!(select_active(&[("a".into(), running.clone()), ("b".into(), running)]).is_err());
    for state in ["failed", "activating", "deactivating", "unknown"] {
        assert!(select_active(&[("a".into(), json!({"manager":{"main_pid":0,"active_state":state}}))]).is_err());
    }
}
#[cfg(unix)]
#[test]
fn durable_phases_lock_and_private_inputs_fail_closed() {
    use std::{
        fs,
        os::unix::fs::{PermissionsExt, symlink},
    };
    let root = unique_switch_root();
    let mut journal = storage::Journal::open(&root, json!({"schema_version":1})).unwrap();
    assert!(storage::Journal::open(&root, json!({"schema_version":1})).is_err());
    journal.phase("preparing").unwrap();
    let path = root.join("transaction.json");
    let state: Value = serde_json::from_slice(&storage::read(&path, true, 65536).unwrap()).unwrap();
    assert_eq!(state["phase"], "preparing");
    journal.phase("rolled_back").unwrap();
    drop(journal);
    let mut journal = storage::Journal::open(&root, json!({"schema_version":1})).unwrap();
    journal.phase("starting_target").unwrap();
    drop(journal);
    assert!(storage::Journal::open(&root, json!({"schema_version":1})).is_err());
    let alias = root.join("alias");
    symlink(&path, &alias).unwrap();
    assert!(storage::read(&alias, true, 65536).is_err());
    assert!(storage::read(&path, true, 1).is_err());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(storage::read(&path, true, 65536).is_err());
    assert!(storage::read(&path, false, 65536).is_ok());
    fs::remove_dir_all(root).unwrap();
}
#[cfg(unix)]
#[test]
fn dropping_the_journal_releases_the_lock_while_a_forked_child_still_holds_its_descriptor() {
    let root = unique_switch_root();
    let journal = storage::Journal::open(&root, json!({"schema_version":1})).unwrap();
    let child = ForkedChild::fork();
    drop(journal);
    let reopened = storage::Journal::open(&root, json!({"schema_version":1}));
    child.release();
    assert!(reopened.is_ok());
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}
#[cfg(unix)]
struct ForkedChild {
    pid: libc::pid_t,
    release: std::io::PipeWriter,
}
#[cfg(unix)]
impl ForkedChild {
    fn fork() -> Self {
        use std::io::Read;
        let (mut gate, release) = std::io::pipe().unwrap();
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            drop(release);
            let _ = gate.read(&mut [0u8; 1]);
            unsafe { libc::_exit(0) }
        }
        Self { pid, release }
    }
    fn release(self) {
        use std::io::Write;
        let Self { pid, mut release } = self;
        let _ = release.write_all(&[1]);
        drop(release);
        unsafe { libc::waitpid(pid, std::ptr::null_mut(), 0) };
    }
}

/// A directory name under the temp dir that no other test or process uses.
fn unique_switch_root() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "leleka-switch-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ))
}
