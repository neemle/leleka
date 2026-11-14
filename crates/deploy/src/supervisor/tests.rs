//! Unit tests of the foreground supervisor: UTC formatting, parsing of the gateway status document and of operation
//! records from CLI output, log tail and rotation, the token rule, and atomic private (mode 0600) file writes.

use super::*;

#[test]
fn utc_formatting() {
    assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_utc(1_760_700_000), "2025-10-17T11:20:00Z");
    assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
}

#[test]
fn status_parsing_matches_the_gateway_document() {
    let text = concat!(
        r#"{"schema_version":1,"runtimes":[{"id":"qwen-iq3","connected":true,"epoch":"e","#,
        r#""loaded_handle":null,"model_ready":false,"configuration_action_required":false}]}"#
    );
    assert_eq!(parse_runtime_status(text, "qwen-iq3"), Some((true, false)));
    assert_eq!(parse_runtime_status(text, "other"), None);
    assert_eq!(parse_runtime_status("not json", "qwen-iq3"), None);
    let ready = text.replace("\"model_ready\":false", "\"model_ready\":true");
    assert_eq!(parse_runtime_status(&ready, "qwen-iq3"), Some((true, true)));
}

#[test]
fn operation_records_are_parsed_from_the_cli_output() {
    let load = "{\"operation_id\":\"0f0e\",\"epoch\":\"ab\",\"model\":\"qwen-iq3\"}
{
  \"state\": 1
}
";
    assert_eq!(parse_operation(load), Some(("0f0e".into(), "ab".into())));
    assert_eq!(parse_operation("nothing"), None);
    assert_eq!(
        parse_operation_state(
            "{
  \"state\": 3,
  \"reason\": \"load_failed\"
}"
        ),
        Some(3)
    );
    assert_eq!(parse_operation_state("Error: x"), None);
    check_the_tail_of_a_log();
}

fn check_the_tail_of_a_log() {
    let dir = std::env::temp_dir().join(format!("leleka-tail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("e.log"),
        "a
b
c
d
",
    )
    .unwrap();
    assert_eq!(
        tail_of(&dir.join("e.log"), 2),
        "c
d"
    );
    assert_eq!(tail_of(&dir.join("missing.log"), 2), "");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn token_rule() {
    assert!(valid_token(&"a".repeat(32)));
    assert!(!valid_token(&"a".repeat(31)) && !valid_token(&format!("{} b", "a".repeat(40))));
}

#[test]
fn log_rotation_keeps_one_generation() {
    let dir = std::env::temp_dir().join(format!("leleka-rot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let log = dir.join("engine.log");
    std::fs::write(&log, vec![b'x'; 100]).unwrap();
    assert!(!rotate_log(&log, 1000).unwrap());
    assert!(rotate_log(&log, 50).unwrap());
    assert!(!log.exists() && dir.join("engine.log.1").exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn private_files_are_written_atomically_with_mode_0600() {
    let dir = std::env::temp_dir().join(format!("leleka-priv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("status.json");
    write_private(&file, "one").unwrap();
    write_private(&file, "two").unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "two");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}
