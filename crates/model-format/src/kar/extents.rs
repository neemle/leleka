//! Which bytes of the pinned KAR archive the serve path reads, as a list of extents.
//!
//! Child module of `kar`. The Original serve path reads exactly one thing from the 55.3 GB archive: the rows of the
//! PLE n-gram table (`read_rows_chunk`: 10 bytes of scales and two 20-byte plane rows per row), plus the header, the
//! directory and the two small books it needs at load. Everything else (the level-2 re-encoding of the other shard-0
//! tensors) is never read. This module names the read bytes:
//!
//! * [`KarInspection::serve_reads`] derives them from the directory alone (header, names and directory are read; no
//!   payload byte is), from the same [`VerifiedPart`] geometry the row reader uses, so the list cannot drift from
//!   what `read_rows_chunk` touches (a test reads every row of a synthetic archive through a copy that holds *only*
//!   the extents);
//! * [`normalize_extents`] widens them to whole 4 KiB pages (a sparse memfd allocates pages, never bytes) and merges;
//! * [`digest_extents_with`] is the pinned hash of a sparse copy: SHA-256 over a domain tag, the extent list and the
//!   bytes of the extents, in order;
//! * [`KarCensus`] is the read-only report `examples/kar_census.rs` prints.

use super::{
    KarError, KarInspection, KarNestedRecord, KarTensorSource, PLE_ROWS, Sha256, VerifiedPart, read_at, round_up,
};
use sha2::Digest;

/// Granularity of a sparse copy: the page size of the memfd (and of `mlock`).
pub const EXTENT_ALIGN: u64 = 4096;

/// The two partitions of the pinned `per_layer_token_embd.weight` (order = row order).
pub const PLE_PART_NAMES: [&str; 2] =
    ["per_layer_token_embd.weight#leleka-part-001-of-002", "per_layer_token_embd.weight#leleka-part-002-of-002"];

/// Bytes the serve path reads per PLE row: scales (5 f16 words) and two bit-plane rows (5 words each).
pub const PLE_ROW_SCALE_BYTES: u64 = 10;
pub const PLE_ROW_PLANE_BYTES: u64 = 20;
/// Planes the serve path reads (level 2).
pub const PLE_PLANES: u64 = 2;

/// SHA-256 of the extents of the pinned archive (see [`digest_extents_with`]): 2 extents, 16,000,348,672 bytes,
/// measured on the
/// real archive file on the 5090 server after the `#leleka-part-` rename (2026-12-16, `kar_rename_parts` dry run;
/// the rename rewrites 136 bytes inside the metadata extent and moves no extent, so the extent list itself is
/// unchanged) -- the file
/// that every holder job copies and whose full SHA-256 the engine checks on each of those copies. Hex:
/// ba8cdbeee42d9249352f6264291ecb7e4fb12722e71b87c81d8680e05dd2089b. While it is all zero a sparse copy is refused
/// unless the
/// operator supplies the digest explicitly. Before the rename it was
/// 7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143 (2026-11-02, `kar_census ARCHIVE
/// --hash-extents`, 161.9 s at <= 300 MiB/s).
pub const PLE_EXTENTS_SHA256: [u8; 32] = [
    186, 140, 219, 238, 228, 45, 146, 73, 53, 47, 98, 100, 41, 30, 203, 126, 79, 177, 39, 34, 231, 27, 135, 200, 29,
    134, 128, 224, 93, 210, 8, 155,
];

const DOMAIN: &[u8] = b"leleka-kar-extents-v1\0";
const HASH_CHUNK: usize = 8 << 20;

/// A byte range of the archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Extent {
    pub offset: u64,
    pub len: u64,
}

/// One partition of the PLE table as the census sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartReads {
    pub name: String,
    pub rows: u64,
    pub scales: Extent,
    pub planes: [Extent; 2],
    pub book: Extent,
}

/// What the serve path reads of an archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeReads {
    /// `[0, payload_offset)`: header, directory, names.
    pub metadata: Extent,
    pub parts: Vec<PartReads>,
    /// Exactly the bytes read, sorted and merged where they touch.
    pub exact: Vec<Extent>,
    /// The page-aligned form a sparse copy holds.
    pub extents: Vec<Extent>,
}

/// What the serve path does with a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordClass {
    /// A PLE partition: `read_rows_chunk` reads its scales and two planes.
    PleRows,
    /// A nested (bit-plane) record the serve path never reads from the archive.
    NestedUnread,
    /// A raw record the serve path never reads from the archive.
    RawUnread,
}

#[derive(Clone, Debug)]
pub struct CensusRecord {
    pub name: String,
    pub class: RecordClass,
    pub dimensions: Vec<u64>,
    pub dtype: u8,
    pub n_elements: u64,
    /// Bit-planes physically stored (nested records).
    pub planes_stored: Option<u8>,
    pub section: Extent,
    /// Bytes of this section the serve path reads (exact).
    pub exact_read_bytes: u64,
    /// Bytes of this section a page-aligned sparse copy holds.
    pub extent_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct KarCensus {
    pub archive_bytes: u64,
    pub payload_offset: u64,
    pub records: Vec<CensusRecord>,
    pub serve: ServeReads,
    /// Page-aligned bytes the sparse copy holds inside `[0, payload_offset)`.
    pub metadata_extent_bytes: u64,
}

/// Totals of one class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassTotals {
    pub records: u64,
    pub elements: u64,
    pub section_bytes: u64,
    pub exact_read_bytes: u64,
    pub extent_bytes: u64,
}

mod extent;
pub use extent::*;
mod kar_inspection;
