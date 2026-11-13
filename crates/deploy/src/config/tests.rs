//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

/// Command line as one string with `/` separators, so the expectations read the same on Windows.
fn flat(args: &[String]) -> String {
    args.join(" ").replace('\\', "/")
}

fn config(profile: &str) -> RunConfig {
    let dirs = Dirs {
        prefix: "/opt/leleka".into(),
        state: "/var/lib/leleka/state".into(),
        assets: "/data/leleka".into(),
    };
    RunConfig::new(
        &dirs,
        Ports {
            api: "127.0.0.1:8081".into(),
            engine: "127.0.0.1:18766".into(),
            daemon: "127.0.0.1:18080".into(),
        },
        0,
        Profile::builtin(profile).unwrap(),
        BTreeMap::new(),
    )
}

#[test]
fn server_engine_command_matches_the_documented_one() {
    let args = config("rtx5090-32g").engine_args(KarArg::Fd);
    let text = flat(&args);
    // docs/rust-runtime-run.md, step 1.
    assert!(
        text.starts_with(
            "--listen 127.0.0.1:18766 --token-env LELEKA_RUNTIME_TOKEN --shard0 \
        /data/leleka/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
        ),
        "{text}"
    );
    assert!(text.contains("--gpu 0 --gpu-budget 32819404800 --context-tokens 262144"));
    assert!(text.contains(
        "--kar-archive-fd {FD} --kar-provenance /data/leleka/qwen-iq3-s-l2-v4.kar.provenance.json"
    ));
    assert!(text.contains(
        "--mtp-pack /data/leleka/data/mtp-rt --mtp-staging /var/lib/leleka/state/mtp-staging \
        --backend-mode original --expert-source resident --mtp-rt-dir /data/leleka/data/mtp-rt"
    ));
    // The engine parser reads the first 14 arguments positionally.
    assert_eq!(args[..14].len(), 14);
    assert_eq!(args[12], "--context-tokens");
}

#[test]
fn verify_arguments_keep_the_seven_pairs_and_choose_the_archive_by_profile() {
    let server = config("rtx5090-32g");
    let args = server.verify_args(false);
    assert_eq!(&args[..14], &server.engine_args(KarArg::Fd)[..14]);
    let text = flat(&args);
    assert!(
        text.ends_with("--verify-only --verify-stamps /var/lib/leleka/state/stamps/engine"),
        "{text}"
    );
    assert!(
        !text.contains("--kar-archive") && !text.contains("--backend-mode"),
        "{text}"
    );
    assert!(
        server
            .verify_args(true)
            .contains(&"--verify-rehash".to_owned())
    );
    let laptop = flat(&config("rtx3080-16g").verify_args(true));
    assert!(
        laptop.contains("--kar-archive-file /data/leleka/qwen-iq3-s-l2-v4.kar --kar-provenance"),
        "{laptop}"
    );
}

#[test]
fn stamps_are_in_the_engine_command_unless_switched_off() {
    let mut c = config("rtx5090-32g");
    assert!(
        flat(&c.engine_args(KarArg::Fd))
            .contains("--verify-stamps /var/lib/leleka/state/stamps/engine")
    );
    c.verify_stamps = false;
    assert!(
        !c.engine_args(KarArg::Fd)
            .join(" ")
            .contains("--verify-stamps")
    );
}

#[test]
fn laptop_uses_the_file_source_the_256k_context_and_the_6144_chunk() {
    let config = config("rtx3080-16g");
    assert_eq!(config.kar_arg(), KarArg::File);
    let text = flat(&config.engine_args(config.kar_arg()));
    assert!(text.contains("--kar-archive-file /data/leleka/qwen-iq3-s-l2-v4.kar --kar-provenance"));
    assert!(text.contains("--gpu-budget 16106127360 --context-tokens 262144"));
    assert!(text.contains("--original-prefill-capacity 6144"), "{text}");
    assert!(
        text.contains("--prefix-cache-tail prompt") && text.contains("--prefix-cache-block 6144"),
        "{text}"
    );
    assert!(text.contains("--expert-source mapped"));
    assert!(!text.contains("{FD}"));
}

#[test]
fn the_gguf_ple_profile_passes_no_archive_and_loads_the_native_mtp_profile() {
    let c = config("rtx5090-32g-gguf-ple");
    assert_eq!(c.kar_arg(), KarArg::None);
    assert_eq!(c.mtp_profile(), "qwen4exp-native-mtp-v1");
    let args = c.engine_args(c.kar_arg());
    let text = flat(&args);
    assert!(!text.contains("--kar") && !text.contains("{FD}"), "{text}");
    // the seven fixed pairs stay first and the rest follows without a gap
    assert_eq!(args[12], "--context-tokens");
    assert_eq!(args[14], "--mtp-pack", "{text}");
    assert!(
        text.contains("--backend-mode original --expert-source resident"),
        "{text}"
    );
    assert_eq!(
        c.strata_json()["runtime"]["mode"]["profile_id"],
        "qwen4exp-native-mtp-v1"
    );
    let verify = flat(&c.verify_args(true));
    assert!(!verify.contains("--kar"), "{verify}");
    assert_eq!(
        c.engine_environment()
            .get("LELEKA_PLE_DIRECT")
            .map(String::as_str),
        Some("0")
    );
}

#[test]
fn every_other_profile_keeps_its_archive_arguments_and_profile_id() {
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx3080-16g"] {
        let c = config(name);
        assert_eq!(c.mtp_profile(), "qwen4exp-kar-ple-mtp-v1", "{name}");
        let text = flat(&c.engine_args(c.kar_arg()));
        assert!(
            text.contains("--kar-archive-") && text.contains("--kar-provenance"),
            "{name}: {text}"
        );
        assert!(
            !c.engine_environment().contains_key("LELEKA_PLE_DIRECT"),
            "{name}"
        );
    }
}

fn config_of(profile: &str) -> RunConfig {
    config(profile)
}

#[test]
fn generated_configs_are_consistent() {
    let config = config("rtx5090-32g");
    let daemon = config.daemon_json();
    assert_eq!(daemon["runtimes"][0]["address"], "127.0.0.1:18766");
    assert_eq!(daemon["runtimes"][0]["artifact_digest"], MODEL_DIGEST);
    let strata = config.strata_json();
    assert_eq!(
        strata["runtime"]["address"],
        daemon["runtimes"][0]["address"]
    );
    assert_eq!(
        strata["runtime"]["mode"]["profile_id"],
        "qwen4exp-kar-ple-mtp-v1"
    );
    assert_eq!(
        strata["runtime"]["tokenizer_dir"]
            .as_str()
            .unwrap()
            .replace('\\', "/"),
        "/data/leleka/tokenizer-assets/tokenizer"
    );
    assert_eq!(strata["runtime"]["max_context"], 262144);
    assert_eq!(strata["runtime"]["max_output_tokens"], 32768);
    check_output_ceiling_below_a_small_context();
    // No secret is ever part of a generated config.
    let text = to_file_text(&strata) + &to_file_text(&daemon) + &to_file_text(&config);
    assert!(!text.to_ascii_lowercase().contains("secret"));
}

fn check_output_ceiling_below_a_small_context() {
    // A context of 8K needs a ceiling below it, or `strata-next check-config` refuses the file (the laptop profile used
    // to have one).
    let mut small = config_of("rtx3080-16g");
    small.profile.context_tokens = 8192;
    assert_eq!(small.strata_json()["runtime"]["max_output_tokens"], 8191);
    assert_eq!(
        config_of("rtx3080-16g").strata_json()["runtime"]["max_output_tokens"],
        32768
    );
}

#[test]
fn validation_rejects_non_loopback_and_future_schemas() {
    // Only the API may be bound beyond loopback (container use); the others never.
    let mut open_api = config("rtx5090-32g");
    open_api.ports.api = "0.0.0.0:8081".into();
    assert!(open_api.validate().is_ok());
    assert_eq!(
        probe_address("0.0.0.0:8081"),
        Some("127.0.0.1:8081".parse().unwrap())
    );
    assert_eq!(
        probe_address("127.0.0.1:1"),
        Some("127.0.0.1:1".parse().unwrap())
    );
    assert_eq!(probe_address("nonsense"), None);
    let mut bad = config("rtx5090-32g");
    bad.ports.engine = "0.0.0.0:18766".into();
    assert!(bad.validate().unwrap_err().contains("loopback"));
    let mut bad = config("rtx5090-32g");
    bad.schema_version = 9;
    assert!(bad.validate().unwrap_err().contains("schema_version"));
    assert!(config("rtx3080-16g").validate().is_ok());
}

#[test]
fn round_trip_through_json() {
    let original = config("rtx3080-16g");
    let text = to_file_text(&original);
    let back: RunConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back, original);
}

#[test]
fn env_merge_keeps_secrets_and_updates_the_loader_path() {
    let existing = "# c\nLELEKA_RUNTIME_TOKEN=aaaa\nLD_LIBRARY_PATH=/old\nOTHER=1\n";
    let merged = merge_env(
        existing,
        &[
            ("LD_LIBRARY_PATH", "/new".into()),
            ("LELEKA_GATEWAY_TOKEN", "bbbb".into()),
        ],
    );
    assert_eq!(
        merged,
        "# c\nLELEKA_RUNTIME_TOKEN=aaaa\nLD_LIBRARY_PATH=/new\nOTHER=1\nLELEKA_GATEWAY_TOKEN=bbbb\n"
    );
    assert_eq!(
        merge_env(&merged, &[("LD_LIBRARY_PATH", "/new".into())]),
        merged
    );
}

#[test]
fn tokens_are_printable_distinct_and_long_enough() {
    let (a, b) = (new_token().unwrap(), new_token().unwrap());
    assert_ne!(a, b);
    assert!((32..=4096).contains(&a.len()) && a.bytes().all(|c| (0x21..=0x7e).contains(&c)));
}

#[test]
fn the_prompt_loan_ladder_is_on_for_the_5090_profiles_and_not_for_the_laptop() {
    let key = "LELEKA_PREFILL_LOAN_TIERS";
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        assert_eq!(
            config(name)
                .engine_environment()
                .get(key)
                .map(String::as_str),
            Some("1"),
            "{name}"
        );
    }
    assert!(!config("rtx3080-16g").engine_environment().contains_key(key));
}

#[test]
fn the_switches_that_passed_the_bitwise_gate_are_on_for_the_5090_profiles_only() {
    // teacher-forced identity: 2057 rows, 1036 draft lines, A/A floor (step ledger, rows O8, B3, Q7)
    for key in [
        "LELEKA_DRAFT_CHECK_MERGE",
        "LELEKA_PREFIX_PARK_FAST",
        "LELEKA_DECODE_GRAPH_REUSE",
    ] {
        for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
            assert_eq!(
                config(name)
                    .engine_environment()
                    .get(key)
                    .map(String::as_str),
                Some("1"),
                "{name} {key}"
            );
        }
        assert!(
            !config("rtx3080-16g").engine_environment().contains_key(key),
            "{key}"
        );
    }
}

#[test]
fn the_ple_rows_on_the_draft_chain_are_on_for_the_5090_profiles_only() {
    // teacher-forced identity: 2057 rows, 1036 draft lines, A/A floor, and the verify mode's bit-for-bit comparison of
    // every row taken (docs/experiments/host-round.md); the GGUF PLE profile carries the key too (the profiles differ
    // only in the PLE source) and it does nothing there: there is no KAR cache to gather ahead through
    let key = "LELEKA_PLE_ON_CHAIN";
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        assert_eq!(
            config(name)
                .engine_environment()
                .get(key)
                .map(String::as_str),
            Some("on"),
            "{name}"
        );
    }
    assert!(!config("rtx3080-16g").engine_environment().contains_key(key));
}

#[test]
fn the_lossy_route_tail_skip_reaches_the_engine_environment_of_the_5090_profiles_only() {
    // owner decision 2026-11-13: ON by default on the 5090 (`leleka up` lists both keys in its `engine environment`
    // line); the laptop profile and an operator's `LELEKA_ROUTE_TAIL_SKIP=0` keep it off
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        let env = config(name).engine_environment();
        assert_eq!(env.get("LELEKA_ROUTE_TAIL_SKIP").map(String::as_str), Some("7"), "{name}");
        assert_eq!(env.get("LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED").map(String::as_str), Some("100"), "{name}");
    }
    assert!(!config("rtx3080-16g").engine_environment().contains_key("LELEKA_ROUTE_TAIL_SKIP"));
    let mut operator = config("rtx5090-32g");
    operator.engine_env.insert("LELEKA_ROUTE_TAIL_SKIP".into(), "0".into());
    assert_eq!(operator.engine_environment()["LELEKA_ROUTE_TAIL_SKIP"], "0");
}

#[test]
fn the_server_profile_switches_reach_the_engine_environment_through_the_saved_config() {
    // `up` saves the RunConfig (profile.engine_env inside) as leleka.json; `run` loads it and `start_engine` hands
    // `engine_environment()` to the child (`child_env` sets every pair). The 5090 profile's engine_env must arrive.
    let saved = serde_json::to_string(&config("rtx5090-32g")).unwrap();
    let loaded: RunConfig = serde_json::from_str(&saved).unwrap();
    let env = loaded.engine_environment();
    for (key, value) in [
        ("LELEKA_SM120_ATTN_DAILY_MTP", "1"),
        ("LELEKA_SM120_ATTN_DAILY", "1"),
        ("LELEKA_SM120_GU_SWIGLU", "1"),
        ("LELEKA_ORIGINAL_SERVE_SEED", "off"),
        ("LELEKA_CHAIN", "all"),
    ] {
        assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
    }
    assert!(
        !config("rtx3080-16g")
            .engine_environment()
            .contains_key("LELEKA_SM120_ATTN_DAILY_MTP")
    );
    // an operator's `engine_env` (the `up` resolved one) wins over the profile
    let mut operator = loaded;
    operator
        .engine_env
        .insert("LELEKA_SM120_ATTN_DAILY_MTP".into(), "0".into());
    assert_eq!(
        operator.engine_environment()["LELEKA_SM120_ATTN_DAILY_MTP"],
        "0"
    );
}

#[test]
fn expert_environment_wins_over_the_profile() {
    let mut config = config("rtx3080-16g");
    config
        .profile
        .engine_env
        .insert("LELEKA_ORIGINAL_SERVE_PCIE_FRAC".into(), "0.1".into());
    config
        .engine_env
        .insert("LELEKA_ORIGINAL_SERVE_PCIE_FRAC".into(), "0.2".into());
    config
        .engine_env
        .insert("LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS".into(), "auto".into());
    let env = config.engine_environment();
    assert_eq!(env["LELEKA_ORIGINAL_SERVE_PCIE_FRAC"], "0.2");
    assert_eq!(env["LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS"], "auto");
}

#[test]
fn the_expert_stream_starts_at_1536_rows_for_the_5090_profiles_only() {
    // chunk residual hashes equal, prefill.read -180 ms at tails of 1.5-4k tokens (step ledger, row Q5)
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        assert_eq!(
            config(name)
                .engine_environment()
                .get("STRATA_PREFILL_STREAM_MIN")
                .map(String::as_str),
            Some("1536"),
            "{name}"
        );
    }
    assert!(
        !config("rtx3080-16g")
            .engine_environment()
            .contains_key("STRATA_PREFILL_STREAM_MIN")
    );
}
