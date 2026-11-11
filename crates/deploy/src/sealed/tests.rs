//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn seal_exec_arguments_are_parsed_strictly() {
    let plan = parse_seal_exec(&words(
        "--file /a/b.kar --expect-bytes 55 --sparse-ple -- bash -c x{FD}",
    ))
    .unwrap();
    assert_eq!(
        plan,
        SealExecPlan {
            file: "/a/b.kar".into(),
            expect_bytes: Some(55),
            sparse_ple: true,
            command: words("bash -c x{FD}")
        }
    );
    let full = parse_seal_exec(&words("--file f -- true")).unwrap();
    assert!(!full.sparse_ple && full.expect_bytes.is_none());
    for bad in [
        "",
        "--file f",
        "--file f --",
        "-- true",
        "--file -- true",
        "--file f --expect-bytes x -- true",
        "--file f --expect-bytes -- true",
        "--file f --bogus -- true",
        "--file f true",
    ] {
        assert!(parse_seal_exec(&words(bad)).is_err(), "{bad:?}");
    }
}

#[test]
fn archive_serve_extents_refuses_what_is_not_the_pinned_archive() {
    let path = std::env::temp_dir().join(format!("leleka-not-a-kar-{}", std::process::id()));
    std::fs::write(&path, vec![0u8; 4096]).unwrap();
    let error = archive_serve_extents(&path, 4096).unwrap_err();
    assert!(error.contains("not a valid KAR archive"), "{error}");
    assert!(
        archive_serve_extents(std::path::Path::new("/definitely/not/here"), 1)
            .unwrap_err()
            .contains("cannot open")
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn placeholder_substitution() {
    let args = vec![
        "--kar-archive-fd".to_owned(),
        "{FD}".to_owned(),
        "x{FD}y".to_owned(),
    ];
    assert_eq!(substitute(&args, 7), ["--kar-archive-fd", "7", "x7y"]);
}
