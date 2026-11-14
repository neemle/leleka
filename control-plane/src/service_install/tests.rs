//! Unit tests of the service installer's command lines: the explicit `--start-ready` install, control-only scoped
//! actions, scoped unit names, refused arguments, and the strict readiness options and managed process id.

use super::*;

fn owned(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

/// Arguments that stay refused for a `--start-ready` install: another start mode, a zero timeout, a repeated model.
fn assert_ready_install_suffixes_refused(args: &[String]) {
    for suffix in [
        vec!["--start"],
        vec!["--start-ready"],
        vec!["--ready-timeout-s", "0"],
        vec!["--ready-model", "duplicate"],
    ] {
        let mut bad = args.to_vec();
        bad.extend(suffix.into_iter().map(str::to_owned));
        assert!(install_options(&bad).is_err());
    }
}

/// `--start-ready` needs its readiness options, and a plain install has none.
fn assert_ready_install_is_all_or_nothing(base: &[String], ready: &[String]) {
    let mut without = base.to_vec();
    without.extend(ready[1..].iter().cloned());
    assert!(install_options(&without).is_err());
    let mut missing = base.to_vec();
    missing.push("--start-ready".into());
    assert!(install_options(&missing).is_err());
    assert!(install_options(base).unwrap().1.is_none());
    let mut old = base.to_vec();
    old.push("--start".into());
    assert!(install_options(&old).unwrap().0.start);
}

#[test]
fn ready_install_is_explicit_and_control_compatible() {
    let base = owned(&["--config", "/config", "--working-dir", "/work"]);
    let ready = owned(&[
        "--start-ready",
        "--ready-url",
        "http://127.0.0.1:8080",
        "--ready-model",
        "test",
    ]);
    let mut args = base.clone();
    args.extend(ready.clone());
    let (options, readiness) = install_options(&args).unwrap();
    assert!(options.start && !options.enable);
    let control = ready_control_args(&options, &readiness.unwrap());
    assert_eq!(control_options(&control).unwrap().0, "start-ready");
    assert_ready_install_suffixes_refused(&args);
    assert_ready_install_is_all_or_nothing(&base, &ready);
}
#[test]
fn control_only_explicit_scoped_actions() {
    let args = ["--config", "/a", "--working-dir", "/b"];
    for action in ["status", "start", "stop", "restart", "enable", "disable"] {
        let values = std::iter::once(action)
            .chain(args)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert_eq!(control_options(&values).unwrap().0, action);
        let mut values = values;
        values.push("--start".into());
        assert!(control_options(&values).is_err());
    }
    for action in ["kill", "daemon-reload", "--all", ""] {
        let values = std::iter::once(action)
            .chain(args)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert!(control_options(&values).is_err());
    }
}

fn assert_names_are_scoped() {
    for name in ["strata-next.service", "strata-next-prod_2.service"] {
        assert!(validate_name(name).is_ok());
    }
    for name in [
        "other.service",
        "strata-next-.service",
        "strata-next@a.service",
        "strata-next-../a.service",
        "strata-next-a
.service",
    ] {
        assert!(validate_name(name).is_err());
    }
}

fn assert_install_arguments_refused() {
    for args in [
        vec![],
        vec!["--start", "--start"],
        vec!["--enable", "--enable"],
        vec!["--config", "/a", "--config", "/b"],
        vec!["--enable"],
    ] {
        assert!(parse(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).is_err());
    }
}

#[test]
fn arguments_and_scoped_names() {
    assert_names_are_scoped();
    assert_install_arguments_refused();
    let options =
        parse(&["--config", "/a", "--working-dir", "/b", "--start"].map(str::to_owned)).unwrap();
    assert!(options.start);
    assert!(!options.enable);
    let enabled =
        parse(&["--config", "/a", "--working-dir", "/b", "--enable"].map(str::to_owned)).unwrap();
    assert!(enabled.enable && !enabled.start);
    let invalid_control =
        ["start", "--config", "/a", "--working-dir", "/b", "--enable"].map(str::to_owned);
    assert!(control_options(&invalid_control).is_err());
    assert_eq!(options.unit, "strata-next.service");
}

/// `start-ready` arguments with a complete readiness block (and the bare form refused first).
fn managed_args() -> Vec<String> {
    let mut args = owned(&["start-ready", "--config", "/a", "--working-dir", "/b"]);
    assert!(control_options(&args).is_err());
    args.extend(owned(&[
        "--ready-url",
        "http://127.0.0.1:8080",
        "--ready-model",
        "fixture",
    ]));
    args
}

fn assert_only_managed_actions_take_readiness(args: &mut [String]) {
    for action in ["restart-ready", "drain-stop", "resume"] {
        args[0] = action.into();
        assert!(control_options(args).is_ok());
    }
    for action in ["status", "start", "restart", "enable"] {
        args[0] = action.into();
        assert!(control_options(args).is_err());
    }
}

fn assert_active_pid_is_strict() {
    let good = serde_json::json!({"active_state":"active", "sub_state":"running", "main_pid":123});
    assert_eq!(active_pid(&good).unwrap(), 123);
    for (key, value) in [
        ("main_pid", serde_json::json!(0)),
        ("main_pid", serde_json::json!(4294967296u64)),
        ("main_pid", serde_json::json!("123")),
        ("active_state", serde_json::json!("inactive")),
        ("sub_state", serde_json::json!("dead")),
    ] {
        let mut bad = good.clone();
        bad[key] = value;
        assert!(active_pid(&bad).is_err());
    }
}

#[test]
fn managed_readiness_options_and_active_process_are_strict() {
    let mut args = managed_args();
    assert!(control_options(&args).unwrap().2.is_some());
    assert_only_managed_actions_take_readiness(&mut args);
    args[0] = "start-ready".into();
    args.extend(["--ready-timeout-s", "0"].map(str::to_owned));
    assert!(control_options(&args).is_err());
    assert_active_pid_is_strict();
}
