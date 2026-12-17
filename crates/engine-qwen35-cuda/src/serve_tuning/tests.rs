//! Pins run-time tuning: an empty or unknown document is refused, valid values apply and name the changed members,
//! invalid values change nothing, the resident K/V window is accepted only at its value in force, the prefix cache
//! can be switched off and on, and `describe` reports the engine's defaults.

use super::{OriginalServeOptions, PrefixCacheOptions, PrefixTail, Tuning, describe};

fn base() -> (OriginalServeOptions, u32) {
    let options = OriginalServeOptions {
        prefix_cache: Some(PrefixCacheOptions {
            tail: PrefixTail::Off,
            budget_bytes: None,
            block_tokens: 0,
            retention_s: None,
        }),
        ..OriginalServeOptions::default()
    };
    (options, 262_144)
}

#[test]
fn an_empty_or_unknown_document_is_refused() {
    assert!(Tuning::parse("{}").is_err());
    assert!(Tuning::parse("{\"context\": 5}").unwrap_err().contains("unknown field"));
    assert!(Tuning::parse("not json").is_err());
}

const FULL_DOCUMENT: &str = concat!(
    r#"{"context_tokens":65536,"prefix_cache_tail":"reply","prefix_cache_mib":"20480","#,
    r#""prefill_capacity":8192,"prefix_cache_block":8192,"prefix_retention_min":30,"#,
    r#""cpu_workers":8,"spec_min_p":0.5}"#
);

fn assert_full_document_applied(options: &OriginalServeOptions, context: u32) {
    assert_eq!(context, 65_536);
    assert_eq!(options.prefill_capacity, Some(8192));
    assert_eq!(options.cpu_workers, Some(8));
    assert_eq!(options.spec_min_p, 0.5);
    let prefix = options.prefix_cache.as_ref().unwrap();
    assert_eq!(
        (prefix.tail, prefix.budget_bytes, prefix.block_tokens, prefix.retention_s),
        (PrefixTail::Reply, Some(20_480 << 20), 8192, Some(1800))
    );
}

fn assert_every_member_named(changed: &[&str]) {
    for name in [
        "context_tokens",
        "prefill_capacity",
        "cpu_workers",
        "spec_min_p",
        "prefix_cache_mib",
        "prefix_cache_tail",
        "prefix_cache_block",
        "prefix_retention_min",
    ] {
        assert!(changed.contains(&name), "{name} in {changed:?}");
    }
}

#[test]
fn values_apply_and_the_changed_members_are_named() {
    let (mut options, mut context) = base();
    let tuning = Tuning::parse(FULL_DOCUMENT).unwrap();
    let changed = tuning.apply(&mut options, &mut context).unwrap();
    assert_full_document_applied(&options, context);
    assert_every_member_named(&changed);
    // the same document again changes nothing
    assert!(tuning.apply(&mut options, &mut context).unwrap().is_empty());
}

#[test]
fn invalid_values_change_nothing() {
    for bad in [
        r#"{"context_tokens":0}"#,
        r#"{"context_tokens":300000}"#,
        r#"{"prefill_capacity":5000}"#,
        r#"{"kv_resident":1000}"#,
        r#"{"kv_resident":0}"#, // fixed per process: only the value in force is accepted
        r#"{"cpu_workers":0}"#,
        r#"{"cpu_workers":16}"#,
        r#"{"spec_min_p":1.5}"#,
        r#"{"prefix_cache_tail":"always"}"#,
        r#"{"prefix_cache_mib":"lots"}"#,
        r#"{"prefix_cache_block":300}"#,
        r#"{"prefix_cache_block":8192}"#, // larger than the default 2048 chunk
    ] {
        let (mut options, mut context) = base();
        let before = (options.clone().prefill_capacity, context);
        let result = Tuning::parse(bad).and_then(|t| t.apply(&mut options, &mut context));
        assert!(result.is_err(), "{bad}");
        assert_eq!((options.prefill_capacity, context), before, "{bad} must change nothing");
    }
}

#[test]
fn the_resident_kv_window_is_accepted_only_at_the_value_in_force() {
    let (mut options, mut context) = base();
    let changed = Tuning::parse(r#"{"kv_resident":32768,"context_tokens":100000}"#)
        .unwrap()
        .apply(&mut options, &mut context)
        .unwrap();
    assert_eq!(changed, vec!["context_tokens"]);
    options.kv_resident = Some(40_960);
    assert!(
        Tuning::parse(r#"{"kv_resident":32768}"#)
            .unwrap()
            .apply(&mut options, &mut context)
            .unwrap_err()
            .contains("restart")
    );
    assert!(
        Tuning::parse(r#"{"kv_resident":40960,"prefill_capacity":4096}"#)
            .unwrap()
            .apply(&mut options, &mut context)
            .is_ok()
    );
}

#[test]
fn the_prefix_cache_can_be_switched_off_and_back_on() {
    let (mut options, mut context) = base();
    Tuning::parse(r#"{"prefix_cache_mib":"off"}"#).unwrap().apply(&mut options, &mut context).unwrap();
    assert!(options.prefix_cache.is_none());
    let changed = Tuning::parse(r#"{"prefix_cache_mib":"auto","prefix_cache_tail":"prompt"}"#)
        .unwrap()
        .apply(&mut options, &mut context)
        .unwrap();
    assert_eq!(options.prefix_cache.as_ref().unwrap().tail, PrefixTail::Prompt);
    assert!(changed.contains(&"prefix_cache_mib"));
}

#[test]
fn switching_the_prefix_cache_off_and_back_on_keeps_the_members_that_were_in_force() {
    let (mut options, mut context) = base();
    let on = concat!(
        r#"{"prefill_capacity":8192,"prefix_cache_mib":"6144","prefix_cache_tail":"reply","#,
        r#""prefix_cache_block":8192,"prefix_retention_min":30}"#
    );
    Tuning::parse(on).unwrap().apply(&mut options, &mut context).unwrap();
    Tuning::parse(r#"{"prefix_cache_mib":"0"}"#).unwrap().apply(&mut options, &mut context).unwrap();
    assert!(options.prefix_cache.is_none(), "the cache is off");
    // back on with the budget alone: the members that were in force come back, not the engine's defaults
    Tuning::parse(r#"{"prefix_cache_mib":"12288"}"#).unwrap().apply(&mut options, &mut context).unwrap();
    let prefix = options.prefix_cache.as_ref().unwrap();
    assert_eq!(
        (prefix.budget_bytes, prefix.tail, prefix.block_tokens, prefix.retention_s),
        (Some(12_288 << 20), PrefixTail::Reply, 8192, Some(1_800))
    );
    assert!(options.prefix_cache_off.is_none(), "nothing is remembered while the cache runs");
}

#[test]
fn describe_reports_the_defaults_the_engine_applies() {
    let (options, context) = base();
    let doc = describe(&options, context, 16, Some(13 << 30));
    assert_eq!(doc["prefill_capacity"], 2048);
    assert_eq!(doc["kv_resident"], 32768);
    assert_eq!(doc["prefix_cache"]["requested"], "auto");
    assert_eq!(doc["prefix_cache"]["budget_mib"], 13 * 1024);
    assert_eq!(doc["prefix_cache"]["retention_min"], 60);
}
