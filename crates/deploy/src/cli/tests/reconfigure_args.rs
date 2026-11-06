//! The `reconfigure` arguments: settings, budget, preset and persist taken out of the `up` flags.

use super::*;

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
    check_what_is_a_request_and_what_is_refused();
}

/// The budget or the preset alone is a request; nothing at all is not, and the mistakes are named.
fn check_what_is_a_request_and_what_is_refused() {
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
