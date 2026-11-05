//! Golden cases of the kv topic: each row is what the call site this field replaced returned for that value.
use super::*;

fn kv(pairs: &[(&str, &str)]) -> KvSettings {
    KvSettings::from_source(&MapEnv::of(pairs))
}

fn rows(key: &str, field: fn(&KvSettings) -> bool, unset: bool, values: &[(&str, bool)]) {
    assert_eq!(field(&kv(&[])), unset, "{key} unset");
    for (value, want) in values {
        assert_eq!(field(&kv(&[(key, value)])), *want, "{key}={value:?}");
    }
}

#[test]
fn the_prefill_switches_are_on_unless_exactly_zero() {
    let spellings = [
        ("0", false),
        ("off", true),
        ("1", true),
        ("", true),
        ("00", true),
        (" 0", true),
    ];
    rows(
        "LELEKA_PREFILL_STREAM",
        |k| k.prefill_stream,
        true,
        &spellings,
    );
    rows(
        "LELEKA_PREFILL_MOE_SPAN_CACHE",
        |k| k.prefill_moe_span_cache,
        true,
        &spellings,
    );
    rows(
        "LELEKA_PREFILL_GDN_POOL",
        |k| k.prefill_gdn_pool,
        true,
        &spellings,
    );
    rows(
        "LELEKA_PREFILL_GDN_MIRROR",
        |k| k.prefill_gdn_mirror,
        true,
        &spellings,
    );
    rows(
        "LELEKA_PREFILL_STAGED_INPUT",
        |k| k.prefill_staged_input,
        true,
        &spellings,
    );
}

#[test]
fn the_stream_threshold_is_a_trimmed_usize_with_a_default() {
    assert_eq!(kv(&[]).prefill_stream_min, 4096);
    for (value, want) in [
        ("2048", 2048),
        (" 8192 ", 8192),
        ("0", 0),
        ("-1", 4096),
        ("x", 4096),
        ("", 4096),
        ("1.5", 4096),
    ] {
        assert_eq!(
            kv(&[("STRATA_PREFILL_STREAM_MIN", value)]).prefill_stream_min,
            want,
            "{value:?}"
        );
    }
}

#[test]
fn dense_slab_is_packed_unless_zero_or_off() {
    let spellings = [
        ("0", false),
        ("off", false),
        ("1", true),
        ("on", true),
        ("OFF", true),
        ("", true),
    ];
    rows("LELEKA_DENSE_SLAB", |k| k.dense_slab, true, &spellings);
}

#[test]
fn the_prompt_embedding_alias_spellings_are_exact() {
    let spellings = [
        ("1", true),
        ("on", true),
        ("yes", true),
        ("", false),
        ("0", false),
        ("off", false),
        ("no", false),
        ("true", false),
        ("2", false),
        (" 1", false),
    ];
    rows(
        "LELEKA_PROMPT_EMBED_ALIAS",
        |k| k.prompt_embed_alias,
        false,
        &spellings,
    );
}

#[test]
fn the_legacy_footprint_spellings_are_trimmed() {
    let spellings = [
        ("1", true),
        ("on", true),
        ("yes", true),
        ("true", true),
        (" on ", true),
        ("", false),
        ("0", false),
        ("off", false),
        ("ON", false),
    ];
    rows(
        "LELEKA_FOOTPRINT_LEGACY",
        |k| k.footprint_legacy,
        false,
        &spellings,
    );
}

#[test]
fn the_ple_read_ahead_follows_a_word_or_the_platform() {
    let platform = cfg!(windows);
    assert_eq!(kv(&[]).ple_ahead, platform);
    for (value, want) in [
        ("on", true),
        ("1", true),
        ("yes", true),
        ("off", false),
        ("0", false),
        ("no", false),
    ] {
        assert_eq!(
            kv(&[("LELEKA_PLE_AHEAD", value)]).ple_ahead,
            want,
            "{value:?}"
        );
    }
    for value in ["", "auto", "ON", "true", " on"] {
        assert_eq!(
            kv(&[("LELEKA_PLE_AHEAD", value)]).ple_ahead,
            platform,
            "{value:?}"
        );
    }
    let verify = [("1", true), ("on", false), ("0", false), ("", false)];
    rows(
        "LELEKA_PLE_AHEAD_VERIFY",
        |k| k.ple_ahead_verify,
        false,
        &verify,
    );
}

#[test]
fn the_prefix_retention_is_a_trimmed_u64() {
    assert_eq!(kv(&[]).prefix_retention_s, None);
    for (value, want) in [
        ("3600", Some(3600)),
        (" 60 ", Some(60)),
        ("0", Some(0)),
        ("-1", None),
        ("1.5", None),
        ("x", None),
        ("", None),
    ] {
        assert_eq!(
            kv(&[("LELEKA_PREFIX_RETENTION_S", value)]).prefix_retention_s,
            want,
            "{value:?}"
        );
    }
}

#[test]
fn the_checkpoint_reread_switch_is_set_ness() {
    rows(
        "STRATA_CKPT_REREAD",
        |k| k.ckpt_reread,
        false,
        &[("1", true), ("0", true), ("", true)],
    );
}
