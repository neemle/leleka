//! The memory budget in the engine arguments and environment, and the prefix-cache cap.

use super::{KarSource, Profile};

#[test]
fn the_builtin_profiles_carry_the_memory_budget_into_engine_arguments_and_environment() {
    let server = Profile::builtin("rtx5090-32g").unwrap();
    assert_eq!(
        server.memory.args(),
        [
            "--prefix-cache-mib",
            "6144",
            "--prefix-cache-tail",
            "reply",
            "--prefix-cache-block",
            "8192"
        ]
        .map(str::to_owned)
        .to_vec()
    );
    let mut bad = server.memory.clone();
    bad.prefix_cache_tail = Some("always".into());
    assert!(bad.validate().is_err());
    let env = server.memory.env();
    assert_eq!(env["LELEKA_MEMORY_SOFT_FLOOR_MIB"], "4096");
    assert_eq!(env["LELEKA_MEMORY_HARD_FLOOR_MIB"], "2048");
    assert_eq!(env["LELEKA_MEMORY_LOCK"], "try");
    check_the_laptop_archive_is_a_file();
    check_every_builtin_validates();
}

fn check_the_laptop_archive_is_a_file() {
    let laptop = Profile::builtin("rtx3080-16g").unwrap();
    assert_eq!(
        laptop.memory.env()["LELEKA_MEMORY_LOCK"],
        "off",
        "the laptop archive is a file, not a memfd"
    );
}

fn check_every_builtin_validates() {
    for profile in Profile::builtins() {
        profile.validate().unwrap();
    }
}

#[test]
fn the_5090_profile_carries_an_explicit_prefix_cap_so_freed_ram_cannot_grow_the_store() {
    let server = Profile::builtin("rtx5090-32g").unwrap();
    // 6144 MiB = what `auto` resolves to on this host today (5.7-6.1 GiB, docs/memory-safety.md section 8): behaviour
    // at 245k is unchanged
    assert_eq!(server.memory.prefix_cache_cap_mib(), Some(6144));
    assert!(server.memory.prefix_cache_on());
    assert!(
        server
            .memory
            .args()
            .windows(2)
            .any(|w| w == ["--prefix-cache-mib", "6144"])
    );
    // a cache that fits the cap with room to spare: 245k tokens x 14,208 B + ~4 nodes of ~127 MiB is about 4 GiB
    let session_245k = 245_000u64 * 14_208 + 4 * (127 << 20);
    assert!(session_245k < 6144 << 20, "{session_245k}");
    check_only_an_explicit_nonzero_value_is_a_cap(&server);
    check_the_memfd_profiles_keep_an_explicit_cap();
}

fn check_only_an_explicit_nonzero_value_is_a_cap(server: &Profile) {
    // `auto`, `0`, off and unset are not caps
    for (value, cap) in [
        (Some("auto"), None),
        (Some("0"), None),
        (None, None),
        (Some("8192"), Some(8192)),
    ] {
        let mut memory = server.memory.clone();
        memory.prefix_cache_mib = value.map(str::to_owned);
        assert_eq!(memory.prefix_cache_cap_mib(), cap, "{value:?}");
    }
}

fn check_the_memfd_profiles_keep_an_explicit_cap() {
    // the dedicated memfd profile must keep an explicit cap; the laptop (file archive, mapped experts) is a different
    // machine
    for profile in Profile::builtins()
        .iter()
        .filter(|p| p.kar_source == KarSource::Memfd)
    {
        assert!(
            profile.memory.prefix_cache_cap_mib().is_some(),
            "{} uses `auto`",
            profile.name
        );
    }
}
