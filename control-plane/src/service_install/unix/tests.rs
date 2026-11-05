//! Tests of the unit publication and the `systemctl` wrapper (moved out of service_install.rs, STRA-338 S7).

use super::*;
use std::os::unix::fs::{PermissionsExt, symlink};
#[test]
fn atomic_reuse_and_conflicts_preserve_bytes() {
    let root = std::env::temp_dir().join(format!(
        "strata-unit-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let name = "strata-next-test.service";
    assert!(publish(&root, name, b"one").unwrap());
    let path = root.join(name);
    let inode = fs::metadata(&path).unwrap().ino();
    assert!(!publish(&root, name, b"one").unwrap());
    assert!(publish(&root, name, b"two").is_err());
    assert_eq!(fs::read(&path).unwrap(), b"one");
    assert_eq!(fs::metadata(&path).unwrap().ino(), inode);
    assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
    fs::remove_file(&path).unwrap();
    symlink(root.join("missing"), &path).unwrap();
    assert!(publish(&root, name, b"one").is_err());
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(publish(&root, name, b"one").is_err());
    fs::remove_dir(&path).unwrap();
    assert!(publish(&root, name, b"one").unwrap());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(publish(&root, name, b"one").is_err());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn manager_status_is_limited_and_strict() {
    let good = "ActiveState=active\nSubState=running\nMainPID=123\nUnitFileState=disabled\n";
    let value = parse_status(good).unwrap();
    assert_eq!(value["main_pid"], 123);
    assert_eq!(value["active_state"], "active");
    assert_eq!(value["unit_file_state"], "disabled");
    assert_eq!(
        parse_status("MainPID=0\nSubState=dead\nActiveState=inactive\nUnitFileState=enabled\n")
            .unwrap()["main_pid"],
        0
    );
    for bad in [
        "",
        "MainPID=1\n",
        "ActiveState=active\nSubState=running\nMainPID=-1\n",
        "ActiveState=active\nSubState=running\nMainPID=4294967296\n",
        "ActiveState=active\nSubState=running\nMainPID=+1\n",
        "ActiveState=active\nSubState=secret text\nMainPID=1\n",
    ] {
        assert!(parse_status(bad).is_err());
    }
    assert!(parse_status(&format!("{good}MainPID=2\n")).is_err());
    assert!(parse_status(&format!("{good}Environment=secret\n")).is_err());
    assert!(parse_status(&good.replace("disabled", "")).is_err());
    assert!(parse_status(&format!("{good}UnitFileState=enabled\n")).is_err());
}

#[test]
fn activation_link_conflicts_are_preserved() {
    let root = std::env::temp_dir().join(format!(
        "strata-activation-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let name = "strata-next-activation.service";
    publish(&root, name, b"owned unit").unwrap();
    let path = root.join(name);
    assert!(check_activation_link(&path).is_ok());
    let wants = root.join("default.target.wants");
    fs::create_dir(&wants).unwrap();
    fs::set_permissions(&wants, fs::Permissions::from_mode(0o755)).unwrap();
    let link = wants.join(name);
    symlink(Path::new("..").join(name), &link).unwrap();
    assert!(check_activation_link(&path).is_ok());
    fs::remove_file(&link).unwrap();
    symlink(root.join("foreign"), &link).unwrap();
    let inode = fs::symlink_metadata(&link).unwrap().ino();
    assert!(check_activation_link(&path).is_err());
    assert_eq!(fs::symlink_metadata(&link).unwrap().ino(), inode);
    fs::remove_file(&link).unwrap();
    fs::write(&link, "foreign bytes").unwrap();
    assert!(check_activation_link(&path).is_err());
    assert_eq!(fs::read(&link).unwrap(), b"foreign bytes");
    fs::remove_file(&link).unwrap();
    fs::set_permissions(&wants, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(check_activation_link(&path).is_err());
    fs::remove_dir(&wants).unwrap();
    symlink(&root, &wants).unwrap();
    assert!(check_activation_link(&path).is_err());
    fs::remove_file(&wants).unwrap();
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn failed_and_timed_out_clients_are_reported_and_reaped() {
    assert!(
        bounded(
            tokio::process::Command::new("false").kill_on_drop(true),
            Duration::from_secs(1)
        )
        .await
        .is_err()
    );
    let mut command = tokio::process::Command::new("sleep");
    command.arg("30").kill_on_drop(true);
    let start = std::time::Instant::now();
    let error = bounded(&mut command, Duration::from_millis(20))
        .await
        .unwrap_err();
    assert!(error.contains("killed and reaped"));
    assert!(start.elapsed() < Duration::from_secs(2));
}
