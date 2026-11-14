//! The sparse memfd form of the server profile: its pin, its RAM floor and what is serialized.

use super::{
    ARCHIVE_BYTES, KarSource, MemfdExtents, PinSource, Profile, SPARSE_MEMFD_BYTES_ESTIMATE, extents_sha256,
    sparse_server,
};

#[test]
fn only_the_5090_profile_uses_a_sparse_memfd_and_full_is_never_serialized() {
    for profile in Profile::builtins() {
        let want = if profile.name == "rtx5090-32g" {
            MemfdExtents::PleOnly
        } else {
            MemfdExtents::Full
        };
        assert_eq!(profile.memfd_extents, want, "{}", profile.name);
        assert_eq!(
            serde_json::to_string(&profile)
                .unwrap()
                .contains("\"memfd_extents\":"),
            want == MemfdExtents::PleOnly,
            "{}",
            profile.name
        );
    }
    check_serialization_round_trip();
}

fn check_serialization_round_trip() {
    let mut full = sparse_server();
    full.memfd_extents = MemfdExtents::Full;
    assert!(
        !serde_json::to_string(&full)
            .unwrap()
            .contains("\"memfd_extents\":")
    );
    let text = serde_json::to_string(&sparse_server()).unwrap();
    assert!(text.contains("\"memfd_extents\":\"ple_only\""), "{text}");
    let back: Profile = serde_json::from_str(&text).unwrap();
    assert_eq!(back, sparse_server());
    let mut value: serde_json::Value = serde_json::from_str(
        &serde_json::to_string(&Profile::builtin("rtx5090-32g").unwrap()).unwrap(),
    )
    .unwrap();
    value["memfd_extents"] = "everything".into();
    assert!(serde_json::from_value::<Profile>(value).is_err());
}

#[test]
fn a_sparse_memfd_profile_needs_a_memfd_and_an_explicit_prefix_cap() {
    sparse_server().validate().unwrap();
    // 0 (cache off) and any number are fine; `auto` would refill the freed RAM
    for (value, ok) in [("6144", true), ("0", true), ("auto", false)] {
        let mut profile = sparse_server();
        profile.memory.prefix_cache_mib = Some(value.into());
        assert_eq!(profile.validate().is_ok(), ok, "{value}");
    }
    let mut profile = sparse_server();
    profile.memory.prefix_cache_mib = None;
    assert!(
        profile.validate().is_ok(),
        "no cache at all cannot refill anything"
    );
    let mut file_backed = sparse_server();
    file_backed.kar_source = KarSource::File;
    let error = file_backed.validate().unwrap_err();
    assert!(
        error.contains("ple_only") && error.contains("memfd"),
        "{error}"
    );
    // the same profile in the full form validates with `auto`
    let mut full = Profile::builtin("rtx5090-32g").unwrap();
    full.memfd_extents = MemfdExtents::Full;
    full.memory.prefix_cache_mib = Some("auto".into());
    full.validate().unwrap();
}

#[test]
fn a_sparse_memfd_holds_a_third_of_the_archive_and_lowers_the_ram_the_profile_asks_for() {
    let mut full = Profile::builtin("rtx5090-32g").unwrap();
    full.memfd_extents = MemfdExtents::Full;
    let sparse = sparse_server();
    assert_eq!(full.memfd_bytes(), ARCHIVE_BYTES);
    assert_eq!(sparse.memfd_bytes(), SPARSE_MEMFD_BYTES_ESTIMATE);
    // 320,001,536 rows x 50 B = 16,000,076,800 B are the floor of what the serve path reads
    const {
        assert!(
            SPARSE_MEMFD_BYTES_ESTIMATE > 16_000_076_800
                && SPARSE_MEMFD_BYTES_ESTIMATE < ARCHIVE_BYTES / 3
        )
    };
    assert_eq!(full.min_ram_available(), full.min_ram_available_bytes);
    assert_eq!(
        sparse.min_ram_available(),
        full.min_ram_available_bytes - (ARCHIVE_BYTES - SPARSE_MEMFD_BYTES_ESTIMATE)
    );
    assert!(
        sparse.min_ram_available() > 70_000_000_000 && sparse.min_ram_available() < 80_000_000_000
    );
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    assert_eq!(
        (laptop.memfd_bytes(), laptop.min_ram_available()),
        (0, laptop.min_ram_available_bytes)
    );
}

#[test]
fn the_extents_pin_is_the_compiled_one_or_an_explicit_operator_value_and_never_silent() {
    let compiled = leleka_model_format::kar::PLE_EXTENTS_SHA256;
    if compiled == [0u8; 32] {
        check_an_unmeasured_pin_needs_an_explicit_value();
    } else {
        check_a_measured_pin_wins_over_the_environment(compiled);
    }
}

fn pin_environment(value: &str) -> impl Fn(&str) -> Option<String> {
    let value = value.to_owned();
    move |key: &str| (key == "LELEKA_KAR_EXTENTS_SHA256").then(|| value.clone())
}

fn check_an_unmeasured_pin_needs_an_explicit_value() {
    // not measured yet: the sparse form refuses to start without an explicit value, and says how to get one
    let with = pin_environment;
    let error = extents_sha256(crate::env_settings::nothing).unwrap_err();
    assert!(
        error.contains("kar_census") && error.contains("--hash-extents"),
        "{error}"
    );
    assert!(extents_sha256(&with("zz")).unwrap_err().contains("64 hex"));
    assert!(
        extents_sha256(&with("abcd"))
            .unwrap_err()
            .contains("64 hex")
    );
    let zeros = "00".repeat(32);
    assert!(extents_sha256(&with(&zeros)).unwrap_err().contains("zero"));
    let (pin, source) = extents_sha256(&with(&"ab".repeat(32))).unwrap();
    assert_eq!((pin, source), ([0xab; 32], PinSource::Operator));
}

fn check_a_measured_pin_wins_over_the_environment(compiled: [u8; 32]) {
    // measured: the binary's value wins and an environment value cannot override it
    assert_eq!(
        extents_sha256(crate::env_settings::nothing).unwrap(),
        (compiled, PinSource::Compiled)
    );
    assert_eq!(
        extents_sha256(&pin_environment(&"ab".repeat(32))).unwrap(),
        (compiled, PinSource::Compiled)
    );
}
