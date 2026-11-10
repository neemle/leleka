//! D3 `LELEKA_SM120_WAIT_M_ROWS`: the wait on flag M folded into the copy of the CPU rows
//! (`copy_rows_from_mapped_after`, `verify.cpp:2189`), one launch less per layer.
//!
//! Scaffold only (claude/ffn-scaffold). With the switch on, `wait_cpu` calls `ffn_defer_wait_m` (it records the ring
//! and launches nothing) and the `copy_cpu_rows` that follows calls `ffn_wait_rows`, which must wait on flag M with
//! that ring and copy the rows in one launch.

#[allow(unused_imports)]
use super::*;

impl OriginalVerifyWindowOps<'_, '_, '_> {
    /// Remember the ring of the wait on flag M; the copy of the CPU rows waits for it.
    pub(super) fn ffn_defer_wait_m(&mut self, ring: u32) -> Result<()> {
        self.wait_m_ring = Some(ring);
        Ok(())
    }
    /// Wait on flag M (the deferred ring) and copy the CPU rows of `rows` as one launch.
    pub(super) fn ffn_wait_rows(&mut self, _rows: Rows, _only_cpu_hits: bool) -> Result<()> {
        self.wait_m_ring.take().ok_or(Error::InvalidQwenShape)?;
        Err(Error::UnsupportedQwenOperation)
    }
}
