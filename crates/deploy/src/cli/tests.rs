//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn parse_as(root: bool, args: &[&str]) -> Result<Command, String> {
    let var = |_: &str| None;
    parse(
        &strings(args),
        &Environment {
            root,
            home: Some("/home/para".into()),
            var: &var,
        },
    )
}

#[test]
fn logs_and_report_take_their_own_flags_and_the_locating_ones() {
    let state = if cfg!(windows) {
        "C:\\x\\state"
    } else {
        "/var/lib/x"
    };
    let Ok(Command::Logs(options, logs)) = parse_as(
        false,
        &[
            "logs",
            "--tail",
            "20",
            "--since=15m",
            "--level",
            "warn",
            "--request",
            "0b1c2d3e",
            "--state-dir",
            state,
        ],
    ) else {
        panic!()
    };
    assert_eq!(
        (
            logs.tail,
            logs.since.as_deref(),
            logs.level.as_deref(),
            logs.request.as_deref()
        ),
        (Some(20), Some("15m"), Some("warn"), Some("0b1c2d3e"))
    );
    assert_eq!(options.dirs.state, PathBuf::from(state));
    assert!(
        matches!(parse_as(false, &["logs", "-f", "--source", "api"]), Ok(Command::Logs(_, l)) if l.follow && l.source.as_deref() == Some("api"))
    );
    assert!(parse_as(false, &["logs", "--tail", "0"]).is_err());
    assert!(parse_as(false, &["logs", "--tail", "x"]).is_err());
    assert!(parse_as(false, &["logs", "-f", "--request", "abcdef"]).is_err());
    assert!(parse_as(false, &["logs", "--bogus"]).is_err());
    let Ok(Command::Report(_, report)) = parse_as(false, &["report"]) else {
        panic!()
    };
    assert!(
        !report.yes && report.last == 50 && report.out.is_none(),
        "the opt-in is explicit"
    );
    let Ok(Command::Report(_, report)) =
        parse_as(false, &["report", "--yes", "--last", "200", "--out", "-"])
    else {
        panic!()
    };
    assert!(report.yes && report.last == 200 && report.out.as_deref() == Some("-"));
    assert!(parse_as(false, &["report", "--last", "9999"]).is_err());
    assert!(
        USAGE.contains("leleka logs")
            && USAGE.contains("leleka report")
            && USAGE.contains("--yes")
    );
}

#[cfg(unix)]
#[test]
fn up_defaults_for_a_user() {
    let Command::Up(options) = parse_as(false, &["up"]).unwrap() else {
        panic!()
    };
    assert_eq!(
        options.dirs.assets,
        PathBuf::from("/home/para/.local/share/leleka/assets")
    );
    assert_eq!(options.ports.api, "127.0.0.1:8081");
    assert!(options.fetch && options.install_cublas && !options.dry_run);
    assert_eq!(options.mode, ModeChoice::Auto);
    assert_eq!(options.timeout_s, 3600);
}

#[test]
fn the_expert_profile_flags_parse_and_exclude_each_other() {
    let Command::Up(options) = parse_as(
        false,
        &["up", "--expert-profile-file", "/mnt/usb/expert-profile.bin"],
    )
    .unwrap() else {
        panic!()
    };
    assert_eq!(
        options.expert_profile_file,
        Some(PathBuf::from("/mnt/usb/expert-profile.bin"))
    );
    assert!(!options.no_expert_tier);
    let Command::Up(options) = parse_as(false, &["up", "--no-expert-tier"]).unwrap() else {
        panic!()
    };
    assert!(options.no_expert_tier && options.expert_profile_file.is_none());
    let Command::Up(options) = parse_as(false, &["up"]).unwrap() else {
        panic!()
    };
    assert!(!options.no_expert_tier && options.expert_profile_file.is_none());
    let error = parse_as(
        false,
        &["up", "--no-expert-tier", "--expert-profile-file", "/x"],
    )
    .unwrap_err();
    assert!(error.contains("contradict"), "{error}");
    assert!(parse_as(false, &["up", "--no-expert-tier=1"]).is_err());
}

#[test]
fn flags_accept_both_forms_and_reject_mistakes() {
    let Command::Up(options) = parse_as(
        false,
        &[
            "up",
            "--assets=/data/l",
            "--gpu",
            "1",
            "--foreground",
            "--dry-run",
            "--json",
            "--no-fetch",
            "--api-port=9000",
        ],
    )
    .unwrap() else {
        panic!()
    };
    assert_eq!(options.dirs.assets, PathBuf::from("/data/l"));
    assert_eq!(
        (
            options.gpu,
            options.mode,
            options.dry_run,
            options.json,
            options.fetch
        ),
        (1, ModeChoice::Foreground, true, true, false)
    );
    assert_eq!(options.ports.api, "127.0.0.1:9000");
    for bad in [
        &["up", "--nope"][..],
        &["up", "--gpu"],
        &["up", "--dry-run", "--dry-run"],
        &["up", "--dry-run=1"],
        &["up", "--assets", "relative/dir"],
        &["up", "--api-port", "80"],
        &["up", "--api-port", "9000", "--engine-port", "9000"],
        &["up", "--mode", "weird"],
        &["up", "--foreground", "--mode", "user"],
        &["up", "--gpu-budget-gib", "0"],
        &["up", "--context-tokens", "999999"],
        &["up", "--timeout-s", "0"],
    ] {
        assert!(parse_as(false, bad).is_err(), "{bad:?} should fail");
    }
}

#[test]
fn the_resource_preset_comes_from_the_flag_then_the_environment() {
    use crate::resources::Preset;
    let preset = |args: &[&str]| match parse_as(false, args) {
        Ok(Command::Up(options)) => Ok(options.preset),
        Ok(_) => unreachable!(),
        Err(message) => Err(message),
    };
    assert_eq!(preset(&["up"]), Ok(Preset::Dedicated));
    assert_eq!(
        preset(&["up", "--preset", "workstation"]),
        Ok(Preset::Workstation)
    );
    assert!(
        preset(&["up", "--preset", "shared"])
            .unwrap_err()
            .contains("unknown preset")
    );
}

#[test]
fn reconfigure_collects_the_settings_and_locates_the_service_with_the_up_flags() {
    let Ok(Command::Reconfigure(options, args)) = parse_as(
        false,
        &[
            "reconfigure",
            "--context-tokens",
            "65536",
            "--prefix-cache-tail=reply",
            "--prefix-cache-mib",
            "20480",
            "--spec-min-p",
            "0.5",
            "--state-dir",
            "/var/lib/leleka/state",
        ],
    ) else {
        panic!("reconfigure did not parse");
    };
    assert_eq!(
        options.dirs.state,
        std::path::PathBuf::from("/var/lib/leleka/state")
    );
    assert!(!args.needs_restart() && !args.persist);
    let value = serde_json::Value::Object(args.settings);
    assert_eq!(value["context_tokens"], 65536);
    assert_eq!(value["prefix_cache_tail"], "reply");
    assert_eq!(value["prefix_cache_mib"], "20480");
    assert_eq!(value["spec_min_p"], 0.5);
    assert!(
        parse_as(false, &["reconfigure"])
            .unwrap_err()
            .contains("at least one setting")
    );
    assert!(
        parse_as(false, &["reconfigure", "--cpu-workers", "many"])
            .unwrap_err()
            .contains("whole number")
    );
    assert!(
        parse_as(
            false,
            &["reconfigure", "--cpu-workers", "4", "--cpu-workers", "5"]
        )
        .unwrap_err()
        .contains("twice")
    );
}

#[test]
fn reconfigure_takes_the_budget_the_preset_and_persist_out_of_the_up_flags() {
    let Ok(Command::Reconfigure(options, args)) = parse_as(
        false,
        &[
            "reconfigure",
            "--gpu-budget-gib",
            "24",
            "--preset=workstation",
            "--persist",
            "--context-tokens",
            "65536",
            "--state-dir",
            "/s",
        ],
    ) else {
        panic!("reconfigure did not parse");
    };
    assert!(args.needs_restart() && args.persist);
    assert_eq!(args.gpu_budget_gib, Some(24));
    assert_eq!(args.preset, Some(crate::resources::Preset::Workstation));
    assert_eq!(args.settings["context_tokens"], 65536);
    // they are the restart request, not `up` options: the service is located by the remaining flags only
    assert_eq!(options.dirs.state, std::path::PathBuf::from("/s"));
    assert_eq!(options.gpu_budget_gib, None);
    assert_eq!(options.preset, crate::resources::Preset::Dedicated);
    // the budget or the preset alone is a request; nothing at all is not
    assert!(matches!(
        parse_as(false, &["reconfigure", "--preset", "dedicated"]),
        Ok(Command::Reconfigure(..))
    ));
    assert!(matches!(
        parse_as(false, &["reconfigure", "--gpu-budget-gib", "20"]),
        Ok(Command::Reconfigure(..))
    ));
    assert!(
        parse_as(false, &["reconfigure", "--persist"])
            .unwrap_err()
            .contains("at least one setting")
    );
    assert!(
        parse_as(false, &["reconfigure", "--gpu-budget-gib", "0"])
            .unwrap_err()
            .contains("1..1024")
    );
    assert!(
        parse_as(false, &["reconfigure", "--gpu-budget-gib", "many"])
            .unwrap_err()
            .contains("whole number")
    );
    assert!(
        parse_as(false, &["reconfigure", "--preset", "shared"])
            .unwrap_err()
            .contains("unknown preset")
    );
    assert!(
        parse_as(
            false,
            &["reconfigure", "--persist=yes", "--cpu-workers", "2"]
        )
        .unwrap_err()
        .contains("no value")
    );
    assert!(
        parse_as(
            false,
            &[
                "reconfigure",
                "--gpu-budget-gib",
                "20",
                "--gpu-budget-gib",
                "21"
            ]
        )
        .unwrap_err()
        .contains("twice")
    );
}

#[test]
fn api_bind_is_explicit_and_only_for_the_api() {
    let Command::Up(options) = parse_as(false, &["up", "--api-bind", "0.0.0.0"]).unwrap()
    else {
        panic!()
    };
    assert_eq!(options.ports.api, "0.0.0.0:8081");
    assert_eq!(options.ports.engine, "127.0.0.1:18766");
    assert!(parse_as(false, &["up", "--api-bind", "localhost"]).is_err());
    assert!(parse_as(false, &["up", "--api-bind", "::"]).is_err());
}

#[cfg(windows)]
#[test]
fn windows_has_no_systemd_modes_and_defaults_to_the_profile() {
    assert!(
        parse_as(false, &["up", "--mode", "system"])
            .unwrap_err()
            .contains("--foreground")
    );
    assert!(parse_as(false, &["up", "--mode=user"]).is_err());
    let Command::Up(options) = parse_as(false, &["up"]).unwrap() else {
        panic!()
    };
    assert!(
        options.dirs.state.ends_with("leleka/state"),
        "{:?}",
        options.dirs
    );
    assert_eq!(options.mode, ModeChoice::Auto);
    assert!(parse_as(false, &["up", "--assets", "D:\\models"]).is_ok());
    assert!(parse_as(false, &["up", "--assets", "models"]).is_err());
}

#[cfg(unix)]
#[test]
fn system_mode_needs_root() {
    assert!(
        parse_as(false, &["up", "--mode", "system"])
            .unwrap_err()
            .contains("root")
    );
    assert!(parse_as(true, &["up", "--mode", "system"]).is_ok());
    let Command::Up(options) = parse_as(true, &["up"]).unwrap() else {
        panic!()
    };
    assert_eq!(options.dirs.prefix, PathBuf::from("/opt/leleka"));
}

#[test]
fn other_commands() {
    assert!(matches!(parse_as(false, &[]).unwrap(), Command::Help));
    assert!(matches!(
        parse_as(false, &["profiles"]).unwrap(),
        Command::Profiles(None)
    ));
    assert!(matches!(
        parse_as(false, &["profiles", "show", "rtx5090-32g"]).unwrap(),
        Command::Profiles(Some(_))
    ));
    let Command::Run { config, kar_fd } = parse_as(
        false,
        &["run", "--config", "/s/leleka.json", "--kar-fd", "3"],
    )
    .unwrap() else {
        panic!()
    };
    assert_eq!((config, kar_fd), (PathBuf::from("/s/leleka.json"), Some(3)));
    assert!(parse_as(false, &["run"]).is_err());
    assert!(parse_as(false, &["frobnicate"]).is_err());
    assert!(matches!(
        parse_as(false, &["exec-inherit", "--", "x"]).unwrap(),
        Command::ExecInherit(_)
    ));
    assert!(matches!(
        parse_as(false, &["seal-exec", "--file", "f", "--", "x"]).unwrap(),
        Command::SealExec(_)
    ));
    assert!(matches!(
        parse_as(false, &["seal-probe", "/x/y"]).unwrap(),
        Command::SealProbe(_)
    ));
    assert!(parse_as(false, &["seal-probe"]).is_err());
}
