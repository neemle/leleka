//! Unit tests of the sealed KAR archive: strict parsing of the seal-exec arguments, the extents of the pinned archive,
//! placeholder substitution, and which memfd a sparse or full profile accepts.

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

#[test]
fn a_sparse_profile_refuses_a_memfd_that_holds_the_whole_archive() {
    use crate::profile::{ARCHIVE_BYTES, MemfdExtents::*, SPARSE_MEMFD_BYTES_ESTIMATE};
    // the sparse copy and the slack above it pass; the whole archive (55.3 GB) does not
    single_copy_verdict(PleOnly, SPARSE_MEMFD_BYTES_ESTIMATE, false).unwrap();
    single_copy_verdict(
        PleOnly,
        SPARSE_MEMFD_BYTES_ESTIMATE + SINGLE_COPY_SLACK_BYTES,
        false,
    )
    .unwrap();
    let error = single_copy_verdict(PleOnly, ARCHIVE_BYTES, false).unwrap_err();
    assert!(
        error.contains("51.5 GiB") && error.contains("--sparse-ple"),
        "{error}"
    );
    assert!(
        single_copy_verdict(
            PleOnly,
            SPARSE_MEMFD_BYTES_ESTIMATE + SINGLE_COPY_SLACK_BYTES + 1,
            false
        )
        .is_err()
    );
}

#[test]
fn a_full_profile_or_an_explicit_override_accepts_the_whole_archive() {
    use crate::profile::{ARCHIVE_BYTES, MemfdExtents::*};
    single_copy_verdict(Full, ARCHIVE_BYTES, false).unwrap();
    single_copy_verdict(PleOnly, ARCHIVE_BYTES, true).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn the_allocated_bytes_of_an_inherited_memfd_are_its_blocks_not_its_length() {
    use std::os::{fd::AsRawFd, unix::fs::FileExt};
    // 1 GiB long, nothing written: a hole holds no RAM; 4 MiB written at the start: about 4 MiB held
    let memfd =
        rustix::fs::memfd_create("single-copy-test", rustix::fs::MemfdFlags::CLOEXEC).unwrap();
    let file = std::fs::File::from(memfd);
    file.set_len(1 << 30).unwrap();
    let fd = u32::try_from(file.as_raw_fd()).unwrap();
    assert!(inherited_archive_allocated_bytes(fd).unwrap() < (1 << 20));
    file.write_all_at(&vec![7u8; 4 << 20], 0).unwrap();
    let held = inherited_archive_allocated_bytes(fd).unwrap();
    assert!((4 << 20..64 << 20).contains(&held), "{held}");
}
