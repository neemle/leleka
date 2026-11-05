use super::*;

#[test]
fn only_the_operator_namespace_is_captured() {
    let source = MapEnv::of(&[
        ("LELEKA_A", "1"),
        ("STRATA_B", "2"),
        ("HOME", "/root"),
        ("OTHER_LELEKA_C", "3"),
    ]);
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
