//! The residency guard over a sparse sealed memfd: it locks the extents and nothing else, judges the lock limit by the
//! extents, and leaves every hole a hole. Linux only (memfd, mlock).
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]
#![allow(unsafe_code)]

use leleka_memory::{Governor, GovernorConfig, governor::LockReport, lock::LockOutcome};
use leleka_memory_os::real_governor;
use std::os::fd::{AsFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt};

const PAGE: u64 = 4096;

fn sparse_memfd(pages: u64, data: &[(u64, u64)]) -> std::fs::File {
    // SAFETY: memfd_create returns a fresh descriptor that nothing else owns; File takes ownership of it.
    let f = unsafe {
        let fd = libc::memfd_create(c"leleka-sparse-archive-test".as_ptr(), 0);
        assert!(fd >= 0, "memfd_create failed");
        std::fs::File::from_raw_fd(fd)
    };
    f.set_len(pages * PAGE).unwrap();
    for &(first, count) in data {
        for page in first..first + count {
            f.write_all_at(&vec![0x5Au8; PAGE as usize], page * PAGE).unwrap();
        }
    }
    f
}

fn allocated(f: &std::fs::File) -> u64 {
    f.metadata().unwrap().blocks() * 512
}

fn governor() -> Governor {
    let mut cfg = GovernorConfig::from_env(64 << 30, false, &|_| None).expect("default configuration");
    cfg.lock_mode = leleka_memory::lock::LockMode::Try;
    cfg.heal = true;
    cfg.log = false;
    real_governor(cfg)
}

fn report(r: &Result<LockReport, leleka_memory::Refusal>) -> &LockReport {
    r.as_ref().unwrap_or_else(|e| panic!("guard refused: {e}"))
}

#[test]
fn the_guard_locks_the_extents_of_a_sparse_archive_and_instantiates_no_hole() {
    let data = [(3u64, 5u64), (60, 2), (200, 9)];
    let spans: Vec<(u64, u64)> = data.iter().map(|&(first, n)| (first * PAGE, n * PAGE)).collect();
    let extent_bytes: u64 = spans.iter().map(|s| s.1).sum();
    let f = sparse_memfd(512, &data);
    assert_eq!(allocated(&f), extent_bytes);
    let g = governor();
    let result = g.guard_archive_extents(f.as_fd(), 512 * PAGE, Some(&spans));
    let r = report(&result);
    assert_eq!(r.mapping_bytes, 512 * PAGE);
    assert_eq!(r.extent_bytes, Some(extent_bytes), "the report speaks of the extents");
    println!("lock outcome: {:?}", r.outcome);
    match &r.outcome {
        LockOutcome::Locked { bytes } => assert_eq!(*bytes, extent_bytes),
        // a host that refuses mlock (RLIMIT_MEMLOCK) still must not have touched a hole
        LockOutcome::NotAttempted { .. } | LockOutcome::Partial { .. } => {}
    }
    assert_eq!(allocated(&f), extent_bytes, "locking the extents of a sparse memfd allocated a hole");
    // the residency tick (swap detection and heal) is safe on it too
    assert_eq!(g.residency_tick(), 0);
    assert_eq!(allocated(&f), extent_bytes);
}

#[test]
fn the_full_archive_form_is_unchanged_and_reports_no_extents() {
    let f = sparse_memfd(64, &[(0, 64)]);
    let g = governor();
    let result = g.guard_archive(f.as_fd(), 64 * PAGE);
    let r = report(&result);
    assert_eq!(r.extent_bytes, None);
    assert_eq!(r.mapping_bytes, 64 * PAGE);
    assert_eq!(allocated(&f), 64 * PAGE);
}

#[test]
fn extents_that_do_not_fit_the_descriptor_are_refused_before_any_mapping() {
    let f = sparse_memfd(16, &[(0, 1)]);
    let g = governor();
    for bad in [vec![(1u64, PAGE)], vec![(15 * PAGE, 2 * PAGE)], vec![(0, 2 * PAGE), (PAGE, PAGE)]] {
        let e = g
            .guard_archive_extents(f.as_fd(), 16 * PAGE, Some(&bad))
            .err()
            .unwrap_or_else(|| panic!("{bad:?} accepted"));
        assert!(e.to_string().contains("extents are invalid"), "{e}");
    }
    assert_eq!(allocated(&f), PAGE);
}
