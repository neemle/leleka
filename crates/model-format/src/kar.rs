//! Shared bounded KAR2 persistence, extracted from control-plane/src/kar.rs.
//! Metadata inspection is not serving verification. No CUDA or serving decoder lives here.
//! Archive verification retains one descriptor; the caller guarantees owner-controlled
//! immutable contents from inspection through the complete binding lifetime.

use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

#[derive(Debug)]
pub enum KarError {
    Format(&'static str),
    Range(&'static str),
    Integrity(&'static str),
    Profile(&'static str),
    Allocation,
    Io(std::io::Error),
}
const HEADER_BYTES: usize = 256;
const RECORD_BYTES: usize = 192;
const MAX_TENSORS: usize = 100_000;
const MAX_NAMES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct KarSummary {
    pub archive_bytes: u64,
    pub tensor_count: u32,
    pub total_elements: u64,
    pub source_total_elements: u64,
    pub accounted_bpw: f64,
    pub source_digest: [u8; 32],
    pub source_bytes: u64,
    pub max_planes: u8,
}

#[derive(Clone, Debug)]
pub struct KarTensorSource {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: u8,
    pub digest: [u8; 32],
    pub offset: u64,
    pub section_bytes: u64,
    pub storage_class: u8,
    pub n_elements: u64,
    pub planes_min: u8,
    pub planes_max: u8,
    pub section_offset: u64,
    pub planes_offset: u64,
    pub plane_stride_bytes: u32,
}

type ScalarDecoder = fn(&[u16], &[u16], &[&[u32]], u16, usize, &mut [f32]) -> Result<(), String>;
pub struct KarInspection {
    summary: KarSummary,
    file: File,
    sections: Vec<Section>,
    sources: Vec<KarTensorSource>,
    directory: Vec<u8>,
    /// Offset of the first tensor section (header, directory and names lie before it).
    payload_offset: u64,
    metadata_bytes: u64,
}
pub struct KarImmutableSource {
    inspection: KarInspection,
}

struct Section {
    offset: u64,
    bytes: u64,
    crc32: u32,
}

struct Parsed {
    summary: KarSummary,
    file: File,
    sections: Vec<Section>,
    sources: Vec<KarTensorSource>,
    directory: Vec<u8>,
    payload_offset: u64,
    /// Header + name table + directory: everything `inspect` reads of the file.
    metadata_bytes: u64,
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < table.len() {
        let mut crc = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc >> 1) ^ (0xedb88320u32 & (0u32.wrapping_sub(crc & 1)));
            bit += 1;
        }
        table[byte] = crc;
        byte += 1;
    }
    table
};
// Seven additional zero-byte advances of the ORIGINAL reflected IEEE table.
// These are read-only compile-time tables, with no ISA or host-endian dependency.
const CRC32_SLICES: [[u32; 256]; 7] = {
    let mut tables = [[0; 256]; 7];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = CRC32_TABLE[byte];
        let mut slice = 0;
        while slice < tables.len() {
            crc = (crc >> 8) ^ CRC32_TABLE[(crc & 255) as usize];
            tables[slice][byte] = crc;
            slice += 1;
        }
        byte += 1;
    }
    tables
};

/// Values from a trusted, pinned provenance manifest, not an archive header.
pub struct KarPlePartProvenance {
    pub name: String,
    pub row_base: u64,
    pub row_count: u64,
    pub derived_f32_offset: u64,
    pub derived_f32_sha256: [u8; 32],
}
pub struct KarPleProfileSpec {
    pub archive_bytes: u64,
    pub archive_sha256: [u8; 32],
    pub provenance_sha256: [u8; 32],
    pub virtual_f32_bytes: u64,
    pub virtual_f32_sha256: [u8; 32],
    pub native_shard_sha256: [[u8; 32]; 2],
    pub parts: Vec<KarPlePartProvenance>,
}
pub struct KarPleProfile {
    spec: KarPleProfileSpec,
}
const PLE_ROWS: u64 = 320_001_536;
#[derive(Clone, Copy)]
pub struct KarPleRowPacket {
    payload: [u8; 50],
    partition: u16,
}
#[derive(Clone)]
struct VerifiedPart {
    row_base: u64,
    row_count: u64,
    scales: u64,
    planes: u64,
    stride: u64,
}

/// How the content of the archive was vouched for when it was opened.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KarTrust {
    /// The whole archive was read once and matched its pinned SHA-256 and every section CRC-32.
    FullPass,
    /// A verification stamp for exactly this file in exactly this state (device, inode, size, mtime, ctime) stood in
    /// for the pass.
    Stamp,
    /// The parent process copied this unlinked memfd from a stamped file and said so (`--kar-attested-by-stamp`).
    AttestedMemfd,
    /// A sparse memfd (`verify_sparse`): the bytes of its extents matched the pinned digest of the extents; the rest is
    /// a hole.
    SparseExtents,
}

/// What opening the archive read from it (not what a request reads later): the figures behind the startup log line.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KarStartupRead {
    pub trust: KarTrust,
    /// Header, name table and directory (`inspect`).
    pub metadata_bytes: u64,
    /// The partition books (8 bytes each).
    pub book_bytes: u64,
    /// Bytes hashed by the verification: the whole archive for `FullPass`, the extents for `SparseExtents`, otherwise
    /// 0.
    pub hashed_bytes: u64,
}

pub struct VerifiedKarPleArtifact {
    reader: KarInspection,
    profile: KarPleProfile,
    parts: Vec<VerifiedPart>,
    books: Vec<[u16; 4]>,
    /// Handles with their own file objects for the parallel row reads (`independent_handles`), opened on first use.
    handles: std::sync::OnceLock<Vec<File>>,
    /// Every range the serve path reads (page-aligned, merged): the metadata, the books and the PLE rows.
    serve_extents: Vec<Extent>,
    /// Verified against a pinned digest of `serve_extents` instead of the whole archive (a sparse memfd).
    sparse: bool,
    startup: KarStartupRead,
    /// The state of an ordinary archive file when it was verified (`None` for a sealed memfd, which cannot change, and
    /// where the
    /// platform has no such fields). Every row read compares the open file with it: a write, `touch`, `chmod` or rename
    /// of the
    /// file after verification refuses the read instead of serving bytes nobody checked. See
    /// `identity_recheck_enabled`.
    identity: Option<crate::verify_stamp::FileIdentity>,
}
/// Handles a row read spreads its threads over. On Windows each has a file object of its own (a synchronous handle
/// serializes the
/// requests made through it, whatever the number of threads: 100,000 random reads of a cold chunk took 10 s that way).
const ROW_HANDLES: usize = 16;
/// Rows of the PLE table read through an owned handle of the archive (`VerifiedKarPleArtifact::row_reader`): the same
/// bytes, bounds and refusals as `read_rows_batch`, usable from a thread of its own.
pub struct KarPleRowReader {
    files: Vec<File>,
    parts: Vec<VerifiedPart>,
    archive_bytes: u64,
    identity: Option<crate::verify_stamp::FileIdentity>,
}
/// A row read (three positional reads) that a warm file serves in this many nanoseconds or less takes the single-thread
/// path.
/// Memory-served reads of 10-20 bytes take about 1 us each; a read that waits for a device takes tens of microseconds
/// or more.
const WARM_ROW_NS: u128 = 20_000;
/// After a cold verdict the next calls read in parallel without probing (a cold file would pay the probe's latency each
/// time).
const COLD_SKIP_CALLS: u32 = 256;
static COLD_SKIP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[path = "kar_nested.rs"]
mod nested;
pub use nested::{KarNestedRecord, NESTING_TOPDOWN};

#[path = "kar_extents.rs"]
mod extents;
pub use extents::{
    CensusRecord, EXTENT_ALIGN, Extent, KarCensus, PLE_EXTENTS_SHA256, PLE_PART_NAMES, PLE_PLANES, PLE_ROW_PLANE_BYTES,
    PLE_ROW_SCALE_BYTES, PartReads, RecordClass, ServeReads, digest_extents, digest_extents_with, extents_bytes,
    extents_cover, extents_overlap, normalize_extents,
};

#[cfg(test)]
#[path = "../tests/kar_ple/mod.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/kar_crc_slicing.rs"]
mod crc_slicing_tests;

#[cfg(test)]
#[path = "../tests/kar_extents.rs"]
mod extents_tests;

#[cfg(test)]
mod row_read_tests {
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
            // the file is in the page cache: the probe takes the single-thread path (or, on a loaded machine, falls
            // back to threads;
            // the packets are the same either way)
            COLD_SKIP.store(0, Ordering::Relaxed);
            let probed = read_rows_parallel(&files, &parts, total, None, &rows, 8, 2, true).unwrap();
            assert!(same(&probed, &reference), "case {case}: probing read");
            // after a cold verdict the next calls skip the probe and read in parallel
            COLD_SKIP.store(3, Ordering::Relaxed);
            let parallel = read_rows_parallel(&files, &parts, total, None, &rows, 8, 2, true).unwrap();
            assert!(same(&parallel, &reference), "case {case}: parallel read after a cold verdict");
            assert_eq!(COLD_SKIP.load(Ordering::Relaxed), 2, "a skipped probe uses up one of the skip calls");
            let unprobed = read_rows_parallel(&files, &parts, total, None, &rows, 8, 2, false).unwrap();
            assert!(same(&unprobed, &reference), "case {case}: no probe");
        }
        COLD_SKIP.store(0, Ordering::Relaxed);
        // the refusals are the same as before: a row outside the table, a changed archive length
        let bad = vec![PLE_ROWS; 16];
        assert!(matches!(read_rows_parallel(&files, &parts, total, None, &bad, 8, 2, true), Err(KarError::Range(_))));
        assert!(matches!(
            read_rows_parallel(&files, &parts, total + 1, None, &[1, 2], 8, 2, true),
            Err(KarError::Integrity(_))
        ));
        // a row beyond the partitions' last row is a range error on the probe path as well
        let beyond: Vec<u64> = (0..16).map(|i| 1500 + i).collect();
        assert!(read_rows_parallel(&files, &parts, total, None, &beyond, 8, 2, true).is_err());
        drop(files);
        let _ = std::fs::remove_file(path);
    }

    #[cfg(unix)]
    #[test]
    fn an_ordinary_archive_file_must_still_be_in_the_state_that_was_verified() {
        use std::os::unix::fs::PermissionsExt;
        let (file, parts, total, path) = synthetic();
        let id = crate::verify_stamp::FileIdentity::of(&file.metadata().unwrap()).unwrap();
        let files = vec![file.try_clone().unwrap()];
        let rows: Vec<u64> = vec![3, 999, 1000, 1400];
        let ok = read_rows_parallel(&files, &parts, total, Some(&id), &rows, 8, 2, false).unwrap();
        let reference = read_rows_parallel(&files, &parts, total, None, &rows, 8, 2, false).unwrap();
        assert!(same(&ok, &reference), "the check changes no byte that is returned");
        // a sealed memfd has no identity to compare: the length check alone
        assert!(check_archive_state(&file, total, None).is_ok());
        assert!(
            matches!(check_archive_state(&file, total + 1, Some(&id)), Err(KarError::Integrity(m)) if m.contains("length"))
        );
        // the file is touched (mtime and ctime move, size and bytes do not): refused, on every entry point
        std::thread::sleep(std::time::Duration::from_millis(30));
        let handle = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        handle.set_modified(std::time::SystemTime::now()).unwrap();
        drop(handle);
        let refused = read_rows_parallel(&files, &parts, total, Some(&id), &rows, 8, 2, false);
        assert!(matches!(refused, Err(KarError::Integrity(m)) if m.contains("changed since it was verified")));
        assert!(matches!(check_archive_state(&file, total, Some(&id)), Err(KarError::Integrity(_))));
        // the new state is a new identity: verifying again (and stamping) is how the service goes on
        let id2 = crate::verify_stamp::FileIdentity::of(&file.metadata().unwrap()).unwrap();
        assert_ne!(id, id2);
        assert!(read_rows_parallel(&files, &parts, total, Some(&id2), &rows, 8, 2, false).is_ok());
        // chmod alone moves ctime and is refused too
        std::thread::sleep(std::time::Duration::from_millis(30));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400)).unwrap();
        assert!(matches!(check_archive_state(&file, total, Some(&id2)), Err(KarError::Integrity(_))));
        // the reader a prefill thread owns carries the same state
        let reader = KarPleRowReader {
            files: vec![file.try_clone().unwrap()],
            parts: parts.clone(),
            archive_bytes: total,
            identity: Some(id2),
        };
        assert!(matches!(reader.read_rows(&rows, 4), Err(KarError::Integrity(_))));
        let reader = KarPleRowReader { files, parts, archive_bytes: total, identity: None };
        assert!(same(&reader.read_rows(&rows, 4).unwrap(), &reference));
        let _ = std::fs::remove_file(path);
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
}

mod impl_std_fmt_display;
#[allow(unused_imports)]
pub use impl_std_fmt_display::*;
mod decode_record_range;
#[allow(unused_imports)]
pub use decode_record_range::*;
mod inspect_file;
#[allow(unused_imports)]
pub use inspect_file::*;
mod read_region;
#[allow(unused_imports)]
pub use read_region::*;
mod impl_karpleprofile;
#[allow(unused_imports)]
pub use impl_karpleprofile::*;
mod impl_verifiedkarpleartifact;
#[allow(unused_imports)]
pub use impl_verifiedkarpleartifact::*;
mod independent_handles;
#[allow(unused_imports)]
pub use independent_handles::*;
