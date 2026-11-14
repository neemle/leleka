//! Pins the settings capture: only the operator namespace of the environment is captured, raw values are kept, an
//! empty environment gives every topic's defaults, and the conversation-cache and memory-governor keys are read
//! from the capture.

use super::{EnvSource, MapEnv, ServeSettings, Settings};

#[test]
fn only_the_operator_namespace_is_captured() {
    let source = MapEnv::of(&[("LELEKA_A", "1"), ("STRATA_B", "2"), ("HOME", "/root"), ("OTHER_LELEKA_C", "3")]);
    let settings = Settings::from_source(&source);
    assert_eq!(settings.env().get("LELEKA_A").as_deref(), Some("1"));
    assert_eq!(settings.env().get("STRATA_B").as_deref(), Some("2"));
    assert!(!settings.env().is_set("HOME") && !settings.env().is_set("OTHER_LELEKA_C"));
}

#[test]
fn the_capture_keeps_the_raw_value() {
    let raw = std::ffi::OsString::from("x");
    let settings = Settings::from_source(&MapEnv::new().with_os("LELEKA_RAW", raw.clone()));
    assert_eq!(settings.env().get_os("LELEKA_RAW"), Some(raw));
}

#[test]
fn an_empty_environment_gives_the_defaults_of_every_topic() {
    let settings = Settings::from_source(&MapEnv::new());
    assert_eq!(settings.serve, ServeSettings::from_source(&MapEnv::new()));
}

#[test]
fn the_conversation_cache_policy_reads_its_two_knobs_from_the_capture() {
    use crate::conversation::resident::ResidentPolicy;
    let read = |pairs: &[(&str, &str)]| ResidentPolicy::from_source(Settings::from_source(&MapEnv::of(pairs)).env());
    assert_eq!(read(&[]), Ok(ResidentPolicy::disabled()));
    let both = read(&[("LELEKA_CONVERSATION_CACHE_MIB", "64"), ("LELEKA_CONVERSATION_CACHE_SLOTS", "2")]).unwrap();
    assert_eq!((both.budget_bytes, both.slots), (64 << 20, 2));
    for (key, value) in [
        ("LELEKA_CONVERSATION_CACHE_MIB", "x"),
        ("LELEKA_CONVERSATION_CACHE_MIB", ""),
        ("LELEKA_CONVERSATION_CACHE_MIB", " 5"),
        ("LELEKA_CONVERSATION_CACHE_MIB", "4194305"),
        ("LELEKA_CONVERSATION_CACHE_SLOTS", "65"),
        ("LELEKA_CONVERSATION_CACHE_SLOTS", "-1"),
    ] {
        assert!(read(&[(key, value)]).is_err(), "{key}={value:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_conversation_cache_value_that_is_not_unicode_is_refused() {
    use crate::conversation::resident::ResidentPolicy;
    use std::os::unix::ffi::OsStringExt;
    let raw = std::ffi::OsString::from_vec(vec![0x36, 0xff]);
    let settings = Settings::from_source(&MapEnv::new().with_os("LELEKA_CONVERSATION_CACHE_MIB", raw));
    assert_eq!(ResidentPolicy::from_source(settings.env()), Err("invalid conversation cache setting"));
}

#[test]
fn the_memory_governor_reads_its_keys_from_the_capture() {
    use leleka_memory::GovernorConfig;
    const MIB: u64 = 1 << 20;
    let read = |pairs: &[(&str, &str)]| {
        let settings = Settings::from_source(&MapEnv::of(pairs));
        GovernorConfig::from_env(121 << 30, false, &|key| settings.env().get(key))
    };
    let cfg = read(&[("LELEKA_MEMORY_SOFT_FLOOR_MIB", "19000"), ("LELEKA_MEMORY_HARD_FLOOR_MIB", "16000")]).unwrap();
    assert_eq!((cfg.policy.soft_floor, cfg.policy.hard_floor), (19000 * MIB, 16000 * MIB));
    assert!(read(&[]).is_ok());
    for (key, value) in [("LELEKA_MEMORY_SOFT_FLOOR_MIB", "lots"), ("LELEKA_MEMORY_CACHE_SHARE_PERCENT", "0")] {
        assert!(read(&[(key, value)]).is_err(), "{key}={value:?}");
    }
}
