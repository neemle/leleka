//! The built-in profiles parse, validate and differ only where their form says so.

use super::{ARCHIVE_BYTES, BUILTIN, ExpertSource, KarSource, Profile, gpu, resolve};

/// The field `$($field).+` of both profiles is the same.
macro_rules! assert_same {
    ($a:expr, $b:expr, $($field:tt).+) => {
        assert!(
            $a.$($field).+ == $b.$($field).+,
            "{} must match rtx5090-32g",
            stringify!($($field).+)
        )
    };
}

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
    check_same_engine_configuration(&server, &file);
    assert_eq!(file.memory.prefix_cache_mib.as_deref(), Some("6144"));
    assert!(
        file.min_ram_available_bytes + ARCHIVE_BYTES - 5_000_000_000
            <= server.min_ram_available_bytes,
        "the file form does not need the archive's RAM"
    );
    check_never_auto_selected(&file);
}

/// Same engine configuration: only the archive form, the RAM it needs and the cache budget (explicit, so that the RAM
/// the memfd no longer
/// holds is not handed to the prefix cache) and the memfd-only lock/heal switches differ.
fn check_same_engine_configuration(server: &Profile, file: &Profile) {
    assert_same!(server, file, gpu_budget_bytes);
    assert_same!(server, file, context_tokens);
    assert_same!(server, file, prefill_capacity);
    assert_same!(server, file, spec_min_p);
    assert_same!(server, file, expert_profile);
    assert_same!(server, file, engine_env);
    assert_same!(server, file, memory.prefix_cache_tail);
    assert_same!(server, file, memory.prefix_cache_block);
    let floors = |p: &Profile| {
        (
            p.memory.soft_floor_mib,
            p.memory.hard_floor_mib,
            p.memory.reserve_mib,
        )
    };
    assert!(
        floors(server) == floors(file),
        "floors must match rtx5090-32g"
    );
}

/// An experimental profile: no GPU is ever matched to it, so `auto` keeps choosing exactly one profile.
fn check_never_auto_selected(file: &Profile) {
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
    check_same_serve_configuration(&server, &ggufp);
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
    check_ple_reader_family_only(&ggufp);
}

fn check_same_serve_configuration(server: &Profile, ggufp: &Profile) {
    assert_same!(server, ggufp, gpu_budget_bytes);
    assert_same!(server, ggufp, context_tokens);
    assert_same!(server, ggufp, prefill_capacity);
    assert_same!(server, ggufp, spec_min_p);
    assert_same!(server, ggufp, expert_profile);
    assert_same!(server, ggufp, expert_source);
    assert_same!(server, ggufp, memory.prefix_cache_mib);
    assert_same!(server, ggufp, memory.prefix_cache_tail);
    assert_same!(server, ggufp, memory.prefix_cache_block);
}

/// Only the PLE reader family is let through next to the serve-stack switches; the JSON form round-trips.
fn check_ple_reader_family_only(ggufp: &Profile) {
    let mut bad = ggufp.clone();
    bad.engine_env.insert("LELEKA_PLEX".into(), "1".into());
    assert!(bad.validate().is_err());
    let mut json: serde_json::Value = serde_json::to_value(ggufp).unwrap();
    assert_eq!(json["kar_source"], "none");
    json["kar_source"] = "memfd".into();
    let back: Profile = serde_json::from_value(json).unwrap();
    assert_eq!(back.kar_source, KarSource::Memfd);
}

#[test]
fn only_the_server_profile_turns_the_prompt_routing_seed_off() {
    // placement-class setting (docs/experiments/decode-tail-5090.md): off for the 5090 profile, the engine default and
    // the laptop profile are unchanged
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
    // bitwise draft-attention kernels of the compute capability 12 card (docs/experiments/draft-round-5090.md); the
    // laptop (sm_86) has no companion for them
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
fn only_the_5090_profiles_enable_the_sm120_main_attention_and_swiglu_kernels() {
    // lever 1 of the speed program: the main attention and the gate/up SwiGLU kernels of the same card, bitwise
    // identical on the teacher-forced gate (docs/experiments/codex-compare-speed-gap.md), decode +1.85 % paired
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        let profile = Profile::builtin(name).unwrap();
        for key in SM120_MAIN_KERNEL_KEYS {
            assert_eq!(profile.engine_env.get(key).map(String::as_str), Some("1"), "{name} {key}");
        }
    }
    for key in SM120_MAIN_KERNEL_KEYS {
        assert!(!laptop.engine_env.contains_key(key), "{key}");
    }
}

#[test]
fn only_the_5090_profiles_default_to_global_rank_fill_and_pcie_share_065() {
    // placement-class default of the owner (2026-11-12, step-ledger H4): per-layer quota off, PCIe share 0.65; the
    // laptop profile keeps the engine defaults
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        let env = &Profile::builtin(name).unwrap().engine_env;
        assert_eq!(env.get("LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER").map(String::as_str), Some("no"), "{name}");
        assert_eq!(env.get("LELEKA_ORIGINAL_SERVE_PCIE_FRAC").map(String::as_str), Some("0.65"), "{name}");
    }
    // the laptop pins the global rank fill, which is also the engine's own default (`ExpertTierConfig::off`), and takes
    // no PCIe share: a pageable mapped bank pays more for the copies than the CPU pool does (docs/windows.md)
    assert!(!laptop.engine_env.contains_key("LELEKA_ORIGINAL_SERVE_PCIE_FRAC"));
    assert_eq!(laptop.engine_env.get("LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER").map(String::as_str), Some("no"));
}

#[test]
fn the_laptop_profile_carries_exactly_the_audited_engine_env() {
    // docs/laptop-profile.md "Update 2026-11-13": one pin, nothing else of the 5090 set. A new key here needs its own
    // laptop measurement in that section.
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    let keys: Vec<&str> = laptop.engine_env.keys().map(String::as_str).collect();
    assert_eq!(keys, ["LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER"]);
}

#[test]
fn only_the_5090_profiles_default_to_tier_swap_bursts_every_2_rounds_of_48_swaps() {
    // placement-class default of the owner (2026-11-13, docs/experiments/host-round.md section 5): the engine's own
    // defaults are 4 rounds and 96 swaps (`tail_skip_rank.rs` `off()`), the same swap throughput per round; the laptop
    // profile keeps them
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        let env = &Profile::builtin(name).unwrap().engine_env;
        assert_eq!(env.get("LELEKA_ORIGINAL_SERVE_ADAPT_EVERY").map(String::as_str), Some("2"), "{name}");
        assert_eq!(env.get("LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS").map(String::as_str), Some("48"), "{name}");
    }
    assert!(!laptop.engine_env.keys().any(|key| key.starts_with("LELEKA_ORIGINAL_SERVE_ADAPT_")));
}

#[test]
fn only_the_5090_profiles_turn_the_lossy_route_tail_skip_on() {
    // LOSSY, on by the owner's decision of 2026-11-13 (docs/deploy.md, step-ledger H9): rank 7, off once the VRAM tier
    // holds 100 % of the experts; the laptop profile keeps the engine default (off)
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    for name in ["rtx5090-32g", "rtx5090-32g-file", "rtx5090-32g-gguf-ple"] {
        let env = &Profile::builtin(name).unwrap().engine_env;
        assert_eq!(env.get("LELEKA_ROUTE_TAIL_SKIP").map(String::as_str), Some("7"), "{name}");
        assert_eq!(env.get("LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED").map(String::as_str), Some("100"), "{name}");
    }
    assert!(!laptop.engine_env.keys().any(|key| key.starts_with("LELEKA_ROUTE_")));
}

#[test]
fn engine_env_lets_through_the_two_tail_skip_keys_and_no_other_route_key() {
    let mut profile = Profile::builtin("rtx5090-32g").unwrap();
    profile.engine_env.insert("LELEKA_ROUTE_TAIL_SKIP".into(), "0".into());
    profile.validate().unwrap();
    for refused in ["LELEKA_ROUTE_TAIL", "LELEKA_ROUTE_TAIL_SKIP_X", "LELEKA_ROUTE_OTHER"] {
        let mut bad = Profile::builtin("rtx5090-32g").unwrap();
        bad.engine_env.insert(refused.into(), "1".into());
        assert!(bad.validate().is_err(), "{refused} must stay refused");
    }
}

#[test]
fn a_profile_below_compute_capability_12_refuses_the_switches_without_an_sm86_companion() {
    // `mtp_original_check_batch.ptx` has no sm_86 companion and `sm120_attn_daily.ptx` is not built for sm_86; the
    // engine reads both switches without asking the card, so the driver would refuse the module on the laptop
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    for key in ["LELEKA_DRAFT_CHECK_MERGE", "LELEKA_SM120_ATTN_DAILY_MTP"] {
        let mut bad = laptop.clone();
        bad.engine_env.insert(key.into(), "1".into());
        let message = bad.validate().unwrap_err();
        assert!(message.contains(key) && message.contains("sm_86"), "{message}");
        let mut server = Profile::builtin("rtx5090-32g").unwrap();
        server.engine_env.insert(key.into(), "1".into());
        server.validate().unwrap();
    }
}

/// Engine switches of the compute capability 12 kernels (main attention, gate/up SwiGLU) and of the GDN side streams.
const SM120_MAIN_KERNEL_KEYS: [&str; 11] = [
    "LELEKA_SM120_ATTN_DAILY",
    "LELEKA_SM120_GU_SWIGLU",
    "LELEKA_SM120_SIDE_MIXER",
    "LELEKA_SM120_SIDE_QSA",
    "LELEKA_SM120_SIDE_SHARED",
    "LELEKA_SM120_FUSED_QSA_PRELUDE",
    "LELEKA_DRAFT_FUSED_COMMIT",
    "LELEKA_SM120_COMBINE_VEC4",
    "LELEKA_SM120_DOWN_SUB16",
    "LELEKA_SM120_HITS_IN_COMBINE",
    "LELEKA_SM120_HEAD_CHAIN_BATCH",
];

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
