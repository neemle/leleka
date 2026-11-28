//! Pins the Original-path selection and options: modes parse and print symmetrically, `Auto` takes the Original path
//! only when everything is sealed and fed, explicit `Original` never falls back and names what is missing, `Preview`
//! is never overridden, option bounds, the conversation-cache defaults, and the eight-cell slack of the fit test.

use super::{ConfigFacts, OriginalServeChoice, OriginalServeMode, OriginalServeOptions, PathBuf, choose, context_fits};

fn facts() -> ConfigFacts {
    ConfigFacts {
        kar_inherited: true,
        kar_staged: false,
        mtp: true,
        kar_expert: false,
        gguf_ple: false,
        experimental: false,
        context_tokens: 32768,
    }
}

#[test]
fn modes_parse_and_print_symmetrically() {
    for mode in [OriginalServeMode::Auto, OriginalServeMode::Original, OriginalServeMode::Preview] {
        assert_eq!(OriginalServeMode::parse(mode.as_str()), Some(mode));
    }
    assert_eq!(OriginalServeMode::parse("AUTO"), None);
    assert_eq!(OriginalServeMode::parse(""), None);
}

fn assert_original(mode: OriginalServeMode, facts: &ConfigFacts) {
    assert_eq!(choose(mode, facts, &[]).unwrap(), OriginalServeChoice::Original);
}

fn assert_auto_previews(facts: &ConfigFacts) {
    assert!(
        matches!(choose(OriginalServeMode::Auto, facts, &[]).unwrap(), OriginalServeChoice::Preview { .. }),
        "{facts:?}"
    );
}

fn assert_unsealed_build_stays_on_preview() {
    let OriginalServeChoice::Preview { reason } =
        choose(OriginalServeMode::Auto, &facts(), &["router", "head"]).unwrap()
    else {
        panic!("an unsealed build must stay on the preview path");
    };
    assert!(reason.contains("router") && reason.contains("head"), "{reason}");
}

#[test]
fn auto_takes_the_original_path_only_when_everything_is_sealed_and_fed() {
    assert_original(OriginalServeMode::Auto, &facts());
    assert_unsealed_build_stays_on_preview();
    // the experimental GGUF-PLE opt-in lets the Original path start without an archive, and only that
    let gguf = ConfigFacts { kar_inherited: false, gguf_ple: true, ..facts() };
    assert_original(OriginalServeMode::Auto, &gguf);
    assert_original(OriginalServeMode::Original, &gguf);
    assert_auto_previews(&ConfigFacts { kar_staged: true, ..gguf });
    assert_auto_previews(&ConfigFacts { mtp: false, ..gguf });
    for broken in [
        ConfigFacts { kar_inherited: false, ..facts() },
        ConfigFacts { kar_staged: true, ..facts() },
        ConfigFacts { mtp: false, ..facts() },
        ConfigFacts { kar_expert: true, ..facts() },
        ConfigFacts { experimental: true, ..facts() },
        ConfigFacts { context_tokens: 0, ..facts() },
        ConfigFacts { context_tokens: 262_145, ..facts() },
    ] {
        assert_auto_previews(&broken);
    }
}

#[test]
fn explicit_original_never_falls_back_and_names_what_is_missing() {
    assert_eq!(choose(OriginalServeMode::Original, &facts(), &[]).unwrap(), OriginalServeChoice::Original);
    let missing = choose(OriginalServeMode::Original, &facts(), &["ple_layer1", "hc_read"]).unwrap_err();
    assert!(missing.message.contains("ple_layer1") && missing.message.contains("hc_read"), "{}", missing.message);
    let expert = choose(OriginalServeMode::Original, &ConfigFacts { kar_expert: true, ..facts() }, &[]).unwrap_err();
    assert!(expert.message.contains("KAR expert source"), "{}", expert.message);
    let kar = choose(OriginalServeMode::Original, &ConfigFacts { kar_inherited: false, ..facts() }, &[]).unwrap_err();
    assert!(kar.message.contains("KAR archive"), "{}", kar.message);
    let mtp = choose(OriginalServeMode::Original, &ConfigFacts { mtp: false, ..facts() }, &[]).unwrap_err();
    assert!(mtp.message.contains("MTP"), "{}", mtp.message);
}

#[test]
fn preview_is_never_overridden() {
    assert!(matches!(choose(OriginalServeMode::Preview, &facts(), &[]).unwrap(), OriginalServeChoice::Preview { .. }));
}

#[test]
fn options_validation_bounds_the_chunk_and_the_floor() {
    assert!(OriginalServeOptions::default().validate().is_ok());
    for capacity in [256usize, 2048, 8192] {
        assert!(OriginalServeOptions { prefill_capacity: Some(capacity), ..Default::default() }.validate().is_ok());
    }
    for capacity in [0usize, 100, 16384] {
        assert!(OriginalServeOptions { prefill_capacity: Some(capacity), ..Default::default() }.validate().is_err());
    }
    for floor in [-0.1f32, 1.1, f32::NAN] {
        assert!(OriginalServeOptions { spec_min_p: floor, ..Default::default() }.validate().is_err());
    }
    assert!(OriginalServeOptions { mtp_rt_directory: Some(PathBuf::new()), ..Default::default() }.validate().is_err());
}

#[test]
fn the_conversation_cache_is_on_by_default_and_maps_the_original_flags() {
    let defaults = OriginalServeOptions::default();
    assert_eq!(
        defaults.conversation(&crate::settings::Settings::from_environment().kv).map(|c| c.prompt_cache),
        Some(6),
        "--prompt-cache 6 by default"
    );
    assert!(
        OriginalServeOptions { prompt_cache: 0, ..Default::default() }
            .conversation(&crate::settings::Settings::from_environment().kv)
            .is_none(),
        "--prompt-cache 0 turns it off"
    );
    let on = OriginalServeOptions { prompt_cache: 6, prompt_cache_every: 0, turn_token: None, ..Default::default() };
    assert!(on.validate().is_ok());
    let config = on
        .conversation(&crate::settings::Settings::from_environment().kv)
        .expect("--prompt-cache 6 turns the cache on");
    assert_eq!(
        (config.prompt_cache, config.prompt_cache_every, config.prompt_cache_root, config.turn_token),
        (6, 0, 2048, None)
    );
    assert!(OriginalServeOptions { prompt_cache: 65, ..Default::default() }.validate().is_err());
    assert!(OriginalServeOptions { turn_token: Some(248_320), ..Default::default() }.validate().is_err());
}

#[test]
fn the_request_fits_only_with_the_eight_cell_slack() {
    assert!(context_fits(100, 20, 128));
    assert!(!context_fits(100, 21, 128));
    assert!(!context_fits(usize::MAX, 1, 128));
    assert!(!context_fits(1, usize::MAX, 128));
}
