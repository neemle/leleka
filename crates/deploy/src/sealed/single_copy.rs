//! The single-copy rule for an inherited sealed memfd: a `ple_only` profile must not be handed the whole archive.
//!
//! The lab holder (`scripts/e2e/decode/single-copy-holder.sh`, `kar_holder2.py`) seals the memfd before the engine
//! starts. A holder that copies the whole 55.3 GB archive leaves 36.6 GiB of level-2 re-encodings in shmem that no
//! reader touches, next to the 46.8 GiB resident expert bank (measured on the 5090, 2026-11-09:
//! docs/design/single-copy-ram-2026-11-09.md). The engine still starts with such a memfd (the extents it hashes are
//! inside the full copy), so only this check can make the second copy visible.

use crate::profile::{MemfdExtents, SPARSE_MEMFD_BYTES_ESTIMATE};

/// Environment variable that lets a start proceed with a full memfd where the profile asks for a sparse one.
pub const ALLOW_FULL_MEMFD_ENV: &str = "LELEKA_ALLOW_FULL_MEMFD";

/// Allocated bytes accepted above the extents of the real archive (16,000,348,672 B): metadata pages, huge-page
/// rounding of the shmem allocator and the header block.
pub const SINGLE_COPY_SLACK_BYTES: u64 = 1 << 30;

/// Does the sealed memfd hold only what the profile says it should? `allocated_bytes` is `st_blocks * 512` of the
/// descriptor. A full-copy profile accepts any allocation; a `ple_only` profile accepts the extents plus
/// [`SINGLE_COPY_SLACK_BYTES`], unless `allow_full_copy` is set (an explicit, logged choice of the operator).
pub fn single_copy_verdict(
    form: MemfdExtents,
    allocated_bytes: u64,
    allow_full_copy: bool,
) -> Result<(), String> {
    if form == MemfdExtents::Full || allow_full_copy {
        return Ok(());
    }
    let ceiling = SPARSE_MEMFD_BYTES_ESTIMATE + SINGLE_COPY_SLACK_BYTES;
    if allocated_bytes <= ceiling {
        return Ok(());
    }
    let gib = |bytes: u64| bytes as f64 / 1073741824.0;
    Err(format!(
        concat!(
            "the inherited sealed memfd holds {:.1} GiB of RAM but the profile (memfd_extents=ple_only) ",
            "needs {:.1} GiB: the holder sealed the whole archive, a second copy of model bytes that nothing ",
            "reads next to the resident expert bank. Seal it with `leleka seal-exec --sparse-ple` ",
            "(scripts/e2e/decode/single-copy-holder.sh), or set {}=1 to run with the full copy anyway"
        ),
        gib(allocated_bytes),
        gib(SPARSE_MEMFD_BYTES_ESTIMATE),
        ALLOW_FULL_MEMFD_ENV
    ))
}
