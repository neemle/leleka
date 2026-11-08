//! Row-read tests of the PLE archive: the warm single-thread path against the parallel packets, the file-state guard.

use super::*;
use std::io::Write;
use std::sync::atomic::Ordering;

/// Two partitions over one synthetic file; every byte is below 0x70 so no scale reads as non-finite.
fn synthetic() -> (File, Vec<VerifiedPart>, u64, std::path::PathBuf) {
    let (n0, n1) = (1000u64, 500u64);
    let scales0 = 0u64;
    let planes0 = scales0 + n0 * 10;
    let stride0 = n0 * 20;
    let scales1 = planes0 + 2 * stride0;
    let planes1 = scales1 + n1 * 10;
    let stride1 = n1 * 20;
    let total = planes1 + 2 * stride1;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let bytes: Vec<u8> = (0..total)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 0x70) as u8
        })
        .collect();
    // one file per call: the tests run in parallel and several of them touch, chmod or remove theirs
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("leleka-kar-rows-{}-{:x}-{unique}", std::process::id(), x));
    File::create(&path).unwrap().write_all(&bytes).unwrap();
    let parts = vec![
        VerifiedPart { row_base: 0, row_count: n0, scales: scales0, planes: planes0, stride: stride0 },
        VerifiedPart { row_base: n0, row_count: n1, scales: scales1, planes: planes1, stride: stride1 },
    ];
    (File::open(&path).unwrap(), parts, total, path)
}

fn same(a: &[KarPleRowPacket], b: &[KarPleRowPacket]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.payload == y.payload && x.partition == y.partition)
}

#[test]
fn the_warm_single_thread_read_returns_exactly_the_parallel_packets() {
    let (file, parts, total, path) = synthetic();
    let files = vec![file.try_clone().unwrap(), file.try_clone().unwrap(), file.try_clone().unwrap()];
    let mut x = 7u64;
    for case in 0..40 {
        let rows: Vec<u64> = (0..16)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 33) % 1500
            })
            .collect();
        // the reference: one thread, no probe
        let mut reference = vec![KarPleRowPacket { payload: [0; 50], partition: 0 }; 16];
        read_rows_chunk(&file, &parts, &rows, &mut reference).unwrap();
        check_probe_paths(&files, (&parts, total), &rows, &reference, case);
    }
    COLD_SKIP.store(0, Ordering::Relaxed);
    check_refusals(&files, &parts, total);
    drop(files);
    let _ = std::fs::remove_file(path);
}

/// The packets are the same on every path: probed, parallel after a cold verdict, and without a probe.
fn check_probe_paths(
    files: &[File],
    (parts, total): (&[VerifiedPart], u64),
    rows: &[u64],
    reference: &[KarPleRowPacket],
    case: usize,
) {
    // the file is in the page cache: the probe takes the single-thread path (or, on a loaded machine, falls
    // back to threads; the packets are the same either way)
    COLD_SKIP.store(0, Ordering::Relaxed);
    let probed = read_rows_parallel(view(files, parts, total, None), rows, fan(true)).unwrap();
    assert!(same(&probed, reference), "case {case}: probing read");
    // after a cold verdict the next calls skip the probe and read in parallel
    COLD_SKIP.store(3, Ordering::Relaxed);
    let parallel = read_rows_parallel(view(files, parts, total, None), rows, fan(true)).unwrap();
    assert!(same(&parallel, reference), "case {case}: parallel read after a cold verdict");
    assert_eq!(COLD_SKIP.load(Ordering::Relaxed), 2, "a skipped probe uses up one of the skip calls");
    let unprobed = read_rows_parallel(view(files, parts, total, None), rows, fan(false)).unwrap();
    assert!(same(&unprobed, reference), "case {case}: no probe");
}

/// The archive a test reads rows from.
fn view<'a>(
    files: &'a [File],
    parts: &'a [VerifiedPart],
    archive_bytes: u64,
    identity: Option<&'a crate::verify_stamp::FileIdentity>,
) -> ArchiveView<'a> {
    ArchiveView { files, parts, archive_bytes, identity }
}

/// The fan-out the tests use: up to 8 threads, 2 rows per thread.
fn fan(probes_warm_file: bool) -> FanOut {
    FanOut { max_threads: 8, min_rows_per_thread: 2, probes_warm_file }
}

/// The refusals are the same as before: a row outside the table, a changed archive length.
fn check_refusals(files: &[File], parts: &[VerifiedPart], total: u64) {
    let bad = vec![PLE_ROWS; 16];
    assert!(matches!(read_rows_parallel(view(files, parts, total, None), &bad, fan(true)), Err(KarError::Range(_))));
    assert!(matches!(
        read_rows_parallel(view(files, parts, total + 1, None), &[1, 2], fan(true)),
        Err(KarError::Integrity(_))
    ));
    // a row beyond the partitions' last row is a range error on the probe path as well
    let beyond: Vec<u64> = (0..16).map(|i| 1500 + i).collect();
    assert!(read_rows_parallel(view(files, parts, total, None), &beyond, fan(true)).is_err());
}

#[cfg(unix)]
#[test]
fn an_ordinary_archive_file_must_still_be_in_the_state_that_was_verified() {
    let (file, parts, total, path) = synthetic();
    let id = crate::verify_stamp::FileIdentity::of(&file.metadata().unwrap()).unwrap();
    let files = vec![file.try_clone().unwrap()];
    let rows: Vec<u64> = vec![3, 999, 1000, 1400];
    let ok = read_rows_parallel(view(&files, &parts, total, Some(&id)), &rows, fan(false)).unwrap();
    let reference = read_rows_parallel(view(&files, &parts, total, None), &rows, fan(false)).unwrap();
    assert!(same(&ok, &reference), "the check changes no byte that is returned");
    // a sealed memfd has no identity to compare: the length check alone
    assert!(check_archive_state(&file, total, None).is_ok());
    assert!(
        matches!(check_archive_state(&file, total + 1, Some(&id)), Err(KarError::Integrity(m)) if m.contains("length"))
    );
    let id2 = check_touched_file(&file, view(&files, &parts, total, None), &rows, &path, &id);
    check_chmod_and_reader(&file, files, (parts, total), (&rows, &path), (id2, &reference));
    let _ = std::fs::remove_file(path);
}

/// The file is touched (mtime and ctime move, size and bytes do not): refused, on every entry point; the new state is
/// a new identity: verifying again (and stamping) is how the service goes on. Returns the new identity.
#[cfg(unix)]
fn check_touched_file(
    file: &File,
    archive: ArchiveView<'_>,
    rows: &[u64],
    path: &std::path::Path,
    id: &crate::verify_stamp::FileIdentity,
) -> crate::verify_stamp::FileIdentity {
    let total = archive.archive_bytes;
    std::thread::sleep(std::time::Duration::from_millis(30));
    let handle = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    handle.set_modified(std::time::SystemTime::now()).unwrap();
    drop(handle);
    let refused = read_rows_parallel(ArchiveView { identity: Some(id), ..archive }, rows, fan(false));
    assert!(matches!(refused, Err(KarError::Integrity(m)) if m.contains("changed since it was verified")));
    assert!(matches!(check_archive_state(file, total, Some(id)), Err(KarError::Integrity(_))));
    let id2 = crate::verify_stamp::FileIdentity::of(&file.metadata().unwrap()).unwrap();
    assert_ne!(*id, id2);
    assert!(read_rows_parallel(ArchiveView { identity: Some(&id2), ..archive }, rows, fan(false)).is_ok());
    id2
}

/// chmod alone moves ctime and is refused too; the reader a prefill thread owns carries the same state.
#[cfg(unix)]
fn check_chmod_and_reader(
    file: &File,
    files: Vec<File>,
    (parts, total): (Vec<VerifiedPart>, u64),
    (rows, path): (&[u64], &std::path::Path),
    (id2, reference): (crate::verify_stamp::FileIdentity, &[KarPleRowPacket]),
) {
    use std::os::unix::fs::PermissionsExt;
    std::thread::sleep(std::time::Duration::from_millis(30));
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o400)).unwrap();
    assert!(matches!(check_archive_state(file, total, Some(&id2)), Err(KarError::Integrity(_))));
    let reader = KarPleRowReader {
        files: vec![file.try_clone().unwrap()],
        parts: parts.clone(),
        archive_bytes: total,
        identity: Some(id2),
    };
    assert!(matches!(reader.read_rows(rows, 4), Err(KarError::Integrity(_))));
    let reader = KarPleRowReader { files, parts, archive_bytes: total, identity: None };
    assert!(same(&reader.read_rows(rows, 4).unwrap(), reference));
}
#[test]
fn the_startup_figures_add_up() {
    let read = KarStartupRead { trust: KarTrust::Stamp, metadata_bytes: 1_000, book_bytes: 16, hashed_bytes: 0 };
    assert_eq!(read.total_bytes(), 1_016);
    assert_eq!(read.trust.as_str(), "stamp");
    let full = KarStartupRead { trust: KarTrust::FullPass, hashed_bytes: 55_295_529_472, ..read };
    assert_eq!(full.total_bytes(), 55_295_529_472 + 1_016);
    assert_eq!((KarTrust::AttestedMemfd.as_str(), KarTrust::FullPass.as_str()), ("attested-memfd", "full-pass"));
}
