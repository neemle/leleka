//! Tests of the stager's raw copy boundary: a CopyJob refuses empty, oversized or overlapping parts and writes nothing
//! on refusal, and an expert file map hands out only parts inside the mapping (Windows and Unix test mappings).

use super::*;

/// A `CopyJob` keeps only raw addresses; its own checks are what bound the worker's `copy_nonoverlapping`.
#[test]
fn copy_job_is_bounded_by_the_slot_and_refuses_empty_or_overlapping_parts() {
    let (a, b, c) = ([1u8; 4], [2u8; 6], [3u8; 2]);
    assert!(CopyJob::from_slices([&a, &b, &c], 11).is_err(), "12 bytes into an 11-byte slot");
    assert!(CopyJob::from_slices([&a, &[], &c], 64).is_err(), "empty part");
    let job = CopyJob::from_slices([&a, &b, &c], 12).unwrap();
    assert_eq!(job.bytes(), 12);
    let mut slot = vec![0u8; 12];
    let at = |bytes| WorkerSlot { address: slot.as_ptr() as usize, bytes, event: 0 };
    assert!(job.copy_to(at(11)).is_err(), "slot smaller than the job");
    assert!(slot.iter().all(|b| *b == 0), "nothing written on refusal");
    assert!(job.copy_to(WorkerSlot { address: 0, bytes: 12, event: 0 }).is_err());
    job.copy_to(WorkerSlot { address: slot.as_mut_ptr() as usize, bytes: 12, event: 0 }).unwrap();
    assert_eq!(slot, [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3]);
    // a destination that overlaps a source is refused before any byte moves
    let mut shared = vec![9u8; 16];
    let overlapping = CopyJob::from_slices([&shared[0..4], &shared[4..10], &shared[10..12]], 12).unwrap();
    let base = shared.as_mut_ptr() as usize;
    assert!(overlapping.copy_to(WorkerSlot { address: base + 2, bytes: 12, event: 0 }).is_err());
    assert!(shared.iter().all(|b| *b == 9));
}

/// An 8 KiB read-only view of a temporary file; the map's own Drop unmaps it.
#[cfg(windows)]
fn test_mapping_address() -> usize {
    use std::os::windows::io::AsRawHandle;
    let path = std::env::temp_dir().join(format!("leleka-expert-map-{}.bin", std::process::id()));
    std::fs::write(&path, vec![7u8; 8192]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: a live handle; the view is unmapped by the map's own Drop (the file may be deleted afterwards).
    let view = unsafe { libc::map_file_readonly(file.as_raw_handle().cast(), 0, 8192) };
    drop(file);
    let _ = std::fs::remove_file(&path);
    assert!(!view.is_null());
    view as usize
}

/// An 8 KiB anonymous private mapping; the map's own Drop unmaps it.
#[cfg(unix)]
fn test_mapping_address() -> usize {
    // SAFETY: anonymous private mapping; unmapped by the map's own Drop.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            8192,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED);
    ptr as usize
}

/// `part` is the only way a worker source slice is made from the mapping.
#[test]
fn expert_file_map_part_is_bounded_by_the_mapping() {
    let map = ExpertFileMap { address: test_mapping_address(), bytes: 8192 };
    assert_eq!(map.part(0, 8192).unwrap().len(), 8192);
    assert_eq!(map.part(8191, 1).unwrap().len(), 1);
    assert!(map.part(0, 8193).is_err());
    assert!(map.part(8192, 1).is_err());
    assert!(map.part(8191, 2).is_err());
    assert!(map.part(u64::MAX, 1).is_err());
    assert!(map.part(1, usize::MAX).is_err());
}
