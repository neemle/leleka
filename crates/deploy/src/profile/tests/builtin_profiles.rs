//! The built-in profiles parse, validate and differ only where their form says so.

#[allow(unused_imports)]
use super::*;

#[test]
fn built_in_profiles_parse_and_validate() {
    for profile in Profile::builtins() {
        profile.validate().unwrap();
    }
    assert_eq!(Profile::builtins().len(), 4);
}

#[test]
fn the_file_variant_of_the_server_profile_differs_only_where_the_archive_form_matters() {
    let server = Profile::builtin("rtx5090-32g").unwrap();
    let file = Profile::builtin("rtx5090-32g-file").unwrap();
    file.validate().unwrap();
    assert_eq!(
        (file.kar_source, file.expert_source),
        (KarSource::File, ExpertSource::Resident)
    );
    // same engine configuration: only the archive form, the RAM it needs and the cache budget (explicit, so that the RAM the memfd no longer
    // holds is not handed to the prefix cache) and the memfd-only lock/heal switches differ
    for (name, same) in [
        (
            "gpu_budget_bytes",
            server.gpu_budget_bytes == file.gpu_budget_bytes,
        ),
        (
            "context_tokens",
            server.context_tokens == file.context_tokens,
        ),
        (
            "prefill_capacity",
            server.prefill_capacity == file.prefill_capacity,
        ),
        ("spec_min_p", server.spec_min_p == file.spec_min_p),
        (
            "expert_profile",
            server.expert_profile == file.expert_profile,
        ),
        ("engine_env", server.engine_env == file.engine_env),
        (
            "prefix_cache_tail",
            server.memory.prefix_cache_tail == file.memory.prefix_cache_tail,
        ),
        (
            "prefix_cache_block",
            server.memory.prefix_cache_block == file.memory.prefix_cache_block,
        ),
        (
            "floors",
            (
                server.memory.soft_floor_mib,
                server.memory.hard_floor_mib,
                server.memory.reserve_mib,
            ) == (
                file.memory.soft_floor_mib,
                file.memory.hard_floor_mib,
                file.memory.reserve_mib,
            ),
        ),
    ] {
        assert!(same, "{name} must match rtx5090-32g");
    }
    assert_eq!(file.memory.prefix_cache_mib.as_deref(), Some("6144"));
    assert!(
        file.min_ram_available_bytes + ARCHIVE_BYTES - 5_000_000_000
            <= server.min_ram_available_bytes,
        "the file form does not need the archive's RAM"
    );
    // an experimental profile: no GPU is ever matched to it, so `auto` keeps choosing exactly one profile
    assert!(!file.matches(&gpu("NVIDIA GeForce RTX 5090", 120, 32607)));
    assert_eq!(
        resolve(None, Some(&gpu("NVIDIA GeForce RTX 5090", 120, 32607)))
            .unwrap()
            .name,
        "rtx5090-32g"
    );
    assert_eq!(
        resolve(Some("rtx5090-32g-file"), None).unwrap().kar_source,
        KarSource::File
    );
}

#[test]
fn the_gguf_ple_variant_differs_from_the_server_profile_only_in_the_ple_source() {
    let server = Profile::builtin("rtx5090-32g").unwrap();
    let ggufp = Profile::builtin("rtx5090-32g-gguf-ple").unwrap();
    ggufp.validate().unwrap();
    assert_eq!(ggufp.kar_source, KarSource::None);
    assert_eq!(ggufp.memfd_bytes(), 0);
    assert_eq!(KarSource::None.as_str(), "none");
    for (name, same) in [
        (
            "gpu_budget_bytes",
            server.gpu_budget_bytes == ggufp.gpu_budget_bytes,
        ),
        (
            "context_tokens",
            server.context_tokens == ggufp.context_tokens,
        ),
        (
            "prefill_capacity",
            server.prefill_capacity == ggufp.prefill_capacity,
        ),
        ("spec_min_p", server.spec_min_p == ggufp.spec_min_p),
        (
            "expert_profile",
            server.expert_profile == ggufp.expert_profile,
        ),
        ("expert_source", server.expert_source == ggufp.expert_source),
        (
            "prefix_cache_mib",
            server.memory.prefix_cache_mib == ggufp.memory.prefix_cache_mib,
        ),
        (
            "prefix_cache_tail",
            server.memory.prefix_cache_tail == ggufp.memory.prefix_cache_tail,
        ),
        (
            "prefix_cache_block",
            server.memory.prefix_cache_block == ggufp.memory.prefix_cache_block,
        ),
    ] {
        assert!(same, "{name} must match rtx5090-32g");
    }
    // the engine switches are the server's plus the page-cache form of the PLE reader
    let mut expected = server.engine_env.clone();
    expected.insert("LELEKA_PLE_DIRECT".into(), "0".into());
    expected.insert("LELEKA_ORIGINAL_SERVE_GGUF_PLE".into(), "1".into());
    assert_eq!(ggufp.engine_env, expected);
    // experimental: never auto-selected
    assert!(!ggufp.matches(&gpu("NVIDIA GeForce RTX 5090", 120, 32607)));
    assert_eq!(
        resolve(None, Some(&gpu("NVIDIA GeForce RTX 5090", 120, 32607)))
            .unwrap()
            .name,
        "rtx5090-32g"
    );
    // only the PLE reader family is let through next to the serve-stack switches
    let mut bad = ggufp.clone();
    bad.engine_env.insert("LELEKA_PLEX".into(), "1".into());
    assert!(bad.validate().is_err());
    let mut json: serde_json::Value = serde_json::to_value(&ggufp).unwrap();
    assert_eq!(json["kar_source"], "none");
    json["kar_source"] = "memfd".into();
    let back: Profile = serde_json::from_value(json).unwrap();
    assert_eq!(back.kar_source, KarSource::Memfd);
}

#[test]
fn only_the_server_profile_turns_the_prompt_routing_seed_off() {
    // placement-class setting (docs/experiments/decode-tail-5090.md): off for the 5090 profile, the engine default and the laptop profile are unchanged
    let server = Profile::builtin("rtx5090-32g").unwrap();
    assert_eq!(
        server
            .engine_env
            .get("LELEKA_ORIGINAL_SERVE_SEED")
            .map(String::as_str),
        Some("off")
    );
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    assert!(!laptop.engine_env.contains_key("LELEKA_ORIGINAL_SERVE_SEED"));
}

#[test]
fn only_the_server_profile_enables_the_mtp_draft_attention_switch() {
    // bitwise draft-attention kernels of the compute capability 12 card (docs/experiments/draft-round-5090.md); the laptop (sm_86) has no companion for them
    let server = Profile::builtin("rtx5090-32g").unwrap();
    assert_eq!(
        server
            .engine_env
            .get("LELEKA_SM120_ATTN_DAILY_MTP")
            .map(String::as_str),
        Some("1")
    );
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    assert!(
        !laptop
            .engine_env
            .contains_key("LELEKA_SM120_ATTN_DAILY_MTP")
    );
    // the key space of engine_env still refuses everything else
    let mut bad = server.clone();
    bad.engine_env.insert("LELEKA_SM86_X".into(), "1".into());
    assert!(bad.validate().is_err());
    let mut ok = server;
    ok.engine_env
        .insert("LELEKA_SM120_ATTN_DAILY_MTP".into(), "1".into());
    ok.validate().unwrap();
}

#[test]
fn validation_rejects_unsafe_values() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile
        .engine_env
        .insert("LD_PRELOAD".into(), "/tmp/x.so".into());
    assert!(profile.validate().unwrap_err().contains("LD_PRELOAD"));
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.context_tokens = 524_288;
    assert!(profile.validate().is_err());
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.prefill_capacity = Some(1000);
    assert!(profile.validate().is_err());
    let mut profile = Profile::builtin("rtx3080-16g").unwrap();
    profile.expert_profile = Some("../x".into());
    assert!(profile.validate().is_err());
    profile.expert_profile = Some("/etc/passwd".into());
    assert!(profile.validate().is_err());
}

#[test]
fn memory_budget_validation_rejects_nonsense() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.memory.hard_floor_mib = Some(8192);
    assert!(profile.validate().unwrap_err().contains("hard_floor"));
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.memory.lock = Some("maybe".into());
    assert!(profile.validate().is_err());
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.memory.prefix_cache_mib = Some("lots".into());
    assert!(profile.validate().is_err());
    profile.memory.prefix_cache_mib = Some("0".into());
    assert!(profile.validate().is_ok());
    profile.memory.cache_share_percent = Some(0);
    assert!(profile.validate().is_err());
}

#[test]
fn unknown_fields_in_a_profile_file_are_refused() {
    let text = BUILTIN[0].1.replacen('{', "{\"typo\": 1,", 1);
    assert!(serde_json::from_str::<Profile>(&text).is_err());
}
