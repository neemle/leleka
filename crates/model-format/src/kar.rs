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

/// A selected KAR prefix as the scalar decoder reads it: the f16 group scales, the f16 book of exactly
/// `planes.len()` levels, the bit planes and the group size.
#[derive(Clone, Copy)]
pub struct DecodeSource<'a> {
    pub scales: &'a [u16],
    pub book: &'a [u16],
    pub planes: &'a [&'a [u32]],
    pub group: u16,
}

/// `count` tensor elements from the flat element index `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementRange {
    pub start: usize,
    pub count: usize,
}

type ScalarDecoder = fn(&DecodeSource<'_>, usize, &mut [f32]) -> Result<(), String>;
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
#[path = "kar/row_read_tests.rs"]
mod row_read_tests;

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
