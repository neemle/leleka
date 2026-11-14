//! Unit tests of the Linux sealing: a memfd that is exactly sealed, unlinked and close-on-exec, the byte-exact
//! parallel fill, the sparse copy of extents (and the extents it refuses), and the exec inheritance.

use super::*;
use std::io::Write;
use std::os::unix::fs::MetadataExt;

#[test]
fn seal_is_exact_sealed_unlinked_and_cloexec() {
    let path = std::env::temp_dir().join(format!("leleka-sealed-{}", std::process::id()));
    let payload: Vec<u8> = (0..300_000u32).map(|n| (n % 251) as u8).collect();
    std::fs::write(&path, &payload).unwrap();
    let mut calls = Vec::new();
    let mut sealed = seal_file(&path, Some(payload.len() as u64), &mut |a, b| {
        calls.push((a, b))
    })
    .unwrap();
    let meta = sealed.metadata().unwrap();
    assert!(meta.is_file() && meta.nlink() == 0 && meta.len() == payload.len() as u64);
    assert!(fcntl_get_seals(&sealed).unwrap().contains(SEALS));
    assert!(sealed.write(b"x").is_err() && sealed.set_len(1).is_err());
    assert!(
        rustix::io::fcntl_getfd(&sealed)
            .unwrap()
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
    assert_eq!(
        calls.last(),
        Some(&(payload.len() as u64, payload.len() as u64))
    );
    check_a_reopened_descriptor_keeps_the_checked_properties(&sealed, &path, payload.len());
    std::fs::remove_file(path).unwrap();
}

fn check_a_reopened_descriptor_keeps_the_checked_properties(
    sealed: &File,
    path: &Path,
    length: usize,
) {
    // A descriptor reopened through /proc keeps the properties the engine checks.
    let number = std::os::fd::AsRawFd::as_raw_fd(sealed) as u32;
    let reopened = open_inherited(number).unwrap();
    let meta = reopened.metadata().unwrap();
    assert!(meta.nlink() == 0 && meta.len() == length as u64);
    assert!(seal_file(path, Some(1), &mut |_, _| {}).is_err());
    assert!(open_inherited(1).is_err());
}

#[test]
fn parallel_fill_is_byte_exact_across_chunks_and_reports_the_source_identity() {
    let path = std::env::temp_dir().join(format!("leleka-fill-{}", std::process::id()));
    // Three full chunks and a ragged tail, with a pattern that differs per chunk.
    let size = COPY_CHUNK * 3 + 4097;
    let payload: Vec<u8> = (0..size)
        .map(|n| ((n / 4096) as u8).wrapping_mul(31) ^ (n as u8))
        .collect();
    std::fs::write(&path, &payload).unwrap();
    let (sealed, identity) =
        seal_file_with_identity(&path, Some(size as u64), &mut |_, _| {}).unwrap();
    let identity = identity.expect("a regular file has an identity");
    assert_eq!(identity.size, size as u64);
    let mut copy = vec![0u8; size];
    sealed.read_exact_at(&mut copy, 0).unwrap();
    assert!(
        copy == payload,
        "the memfd must equal the source byte for byte"
    );
    assert!(fcntl_get_seals(&sealed).unwrap().contains(SEALS));
    std::fs::remove_file(path).unwrap();
}

fn blocks_bytes(f: &File) -> u64 {
    f.metadata().unwrap().blocks() * 512
}

fn sparse_test_payload(size: usize) -> Vec<u8> {
    (0..size)
        .map(|n| (((n / 4096) as u8).wrapping_mul(31) ^ (n as u8)) | 1)
        .collect()
}

fn sparse_test_extents() -> [Extent; 3] {
    [
        Extent::new(0, 8192),
        Extent::new(COPY_CHUNK as u64 - 4096, 3 * 4096),
        Extent::new(COPY_CHUNK as u64 * 2 + 4096 * 3, 4096 * 2 + 77),
    ]
}

#[test]
fn a_sparse_seal_copies_only_the_extents_keeps_every_offset_and_leaves_holes() {
    let path = std::env::temp_dir().join(format!("leleka-sparse-{}", std::process::id()));
    // Two full chunks and a bit, so extents span and split across the 32 MiB pieces.
    let size = COPY_CHUNK * 2 + 4096 * 5 + 77;
    let payload = sparse_test_payload(size);
    std::fs::write(&path, &payload).unwrap();
    let extents = sparse_test_extents();
    let want: u64 = extents.iter().map(|e| e.len).sum();
    let mut calls = Vec::new();
    let (mut sealed, identity) = seal_extents(&path, Some(size as u64), &extents, &mut |a, b| {
        calls.push((a, b))
    })
    .unwrap();
    assert!(identity.is_some());
    assert_eq!(
        calls.last(),
        Some(&(want, want)),
        "progress counts the extent bytes"
    );
    // the memfd has the archive's length and the archive's seals
    let meta = sealed.metadata().unwrap();
    assert!(meta.nlink() == 0 && meta.len() == size as u64);
    assert!(fcntl_get_seals(&sealed).unwrap().contains(SEALS));
    assert!(sealed.write(b"x").is_err() && sealed.set_len(1).is_err());
    check_only_the_extents_are_allocated_and_hold_the_source_bytes(&sealed, &extents, &payload);
    std::fs::remove_file(path).unwrap();
}

fn check_only_the_extents_are_allocated_and_hold_the_source_bytes(
    sealed: &File,
    extents: &[Extent],
    payload: &[u8],
) {
    let size = payload.len();
    // only the extents were allocated: pages of data, no page for any hole
    let pages = |e: &Extent| (e.end().div_ceil(4096) - e.offset / 4096) * 4096;
    assert_eq!(blocks_bytes(sealed), extents.iter().map(pages).sum::<u64>());
    assert!(blocks_bytes(sealed) < size as u64 / 4);
    // extents hold the source's bytes at the same offsets; holes read as zeros
    let mut copy = vec![0u8; size];
    sealed.read_exact_at(&mut copy, 0).unwrap();
    for (offset, byte) in copy.iter().enumerate() {
        let inside = extents
            .iter()
            .any(|e| (offset as u64) >= e.offset && (offset as u64) < e.end());
        assert_eq!(
            *byte,
            if inside { payload[offset] } else { 0 },
            "offset {offset}"
        );
    }
    // reading the holes did not allocate them either
    assert_eq!(blocks_bytes(sealed), extents.iter().map(pages).sum::<u64>());
}

#[test]
fn a_sparse_seal_refuses_extents_that_are_empty_unaligned_unsorted_or_outside_and_a_wrong_length() {
    let path = std::env::temp_dir().join(format!("leleka-sparse-bad-{}", std::process::id()));
    std::fs::write(&path, vec![7u8; 5 * 4096]).unwrap();
    let size = Some(5 * 4096);
    for bad in [
        vec![Extent::new(0, 0)],
        vec![Extent::new(1, 4096)],
        vec![Extent::new(4096, 4096), Extent::new(0, 4096)],
        vec![Extent::new(0, 8192), Extent::new(4096, 4096)],
        vec![Extent::new(4 * 4096, 2 * 4096)],
        vec![Extent::new(u64::MAX - 4095, 4096)],
    ] {
        let e = seal_extents(&path, size, &bad, &mut |_, _| {})
            .err()
            .unwrap_or_else(|| panic!("{bad:?} accepted"));
        assert!(e.contains("extent"), "{e}");
    }
    assert!(seal_extents(&path, Some(1), &[Extent::new(0, 4096)], &mut |_, _| {}).is_err());
    // no extents at all is a valid (empty) sparse memfd, not the full copy
    let (empty, _) = seal_extents(&path, size, &[], &mut |_, _| {}).unwrap();
    assert_eq!(blocks_bytes(&empty), 0);
    assert_eq!(empty.metadata().unwrap().len(), 5 * 4096);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn exec_inherit_needs_a_command() {
    assert!(exec_inherit(&[]).is_err());
    assert!(exec_inherit(&["--".into()]).is_err());
    assert!(exec_inherit(&["cmd".into()]).is_err());
}
