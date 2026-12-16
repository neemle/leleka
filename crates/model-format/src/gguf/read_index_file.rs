//! Strict tensor-index read of a GGUF file (count limits, no wide alignment) and the table of values-per-block and
//! bytes-per-block of each tensor kind (block_geometry), kept in step with the pinned Strata reader.

use super::{Cursor, File, IndexRules, Result, Seek, SeekFrom, TensorIndex, parse_index};

pub(super) fn read_index_file(file: &mut File, size: u64, strict: bool) -> Result<TensorIndex> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size);
    let rules = IndexRules {
        counts_ok: |tensors, metadata| tensors <= 1_000_000 && metadata <= 1_000_000,
        reject_wide_alignment: true,
    };
    parse_index(&mut cursor, size, strict, &rules)
}

/// (values per block, bytes per block) of each tensor kind.
///
/// Mirrors Strata 41cf05a0, include/strata/artifact/gguf_reader.hpp at the
/// upstream commit recorded in third_party/strata/UPSTREAM.md, plus the kinds
/// Strata 41cf05a0, tools/gguf_reader.py BLOCK_GEOMETRY knows beyond it (Q8_K 15,
/// IQ1_S 19, F64 28, MXFP4 39, NVFP4 40). Geometry is only a byte count: a
/// consumer that cannot decode a kind still refuses it at use. Differential:
/// control-plane/tests/gguf_header_differential.rs.
const BLOCK_GEOMETRY: &[(u32, u64, u64)] = &[
    (0, 1, 4),
    (1, 1, 2),
    (30, 1, 2),
    (2, 32, 18),
    (3, 32, 20),
    (6, 32, 22),
    (7, 32, 24),
    (8, 32, 34),
    (9, 32, 36),
    (10, 256, 84),
    (11, 256, 110),
    (21, 256, 110),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (15, 256, 292),
    (16, 256, 66),
    (17, 256, 74),
    (18, 256, 98),
    (19, 256, 50),
    (20, 32, 18),
    (22, 256, 82),
    (23, 256, 136),
    (24, 1, 1),
    (28, 1, 8),
    (29, 256, 56),
    (39, 32, 17),
    (40, 64, 36),
    (42, 64, 18),
    // APR trellis types (gguf_reader.hpp 143 to 146, gguf_reader.py BLOCK_GEOMETRY): 128 values per block,
    // PTQ1_0 28 bytes, TQ2_T 34, TQK6 26, TQK7 30
    (143, 128, 28),
    (144, 128, 34),
    (145, 128, 26),
    (146, 128, 30),
    // Trellis experts in rows (TRELLIS_EXPERT_KIND): this engine's own kind, met only in the image it builds in
    // memory from trellis weight files; no published file holds it.
    (200, 256, 98),
];

pub fn block_geometry(kind: u32) -> Option<(u64, u64)> {
    BLOCK_GEOMETRY.iter().find(|entry| entry.0 == kind).map(|entry| (entry.1, entry.2))
}
