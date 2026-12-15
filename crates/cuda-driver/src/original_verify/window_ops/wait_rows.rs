//! D3 `LELEKA_SM120_WAIT_M_ROWS`: the wait on flag M folded into the copy of the CPU rows
//! (`copy_rows_from_mapped_after`, `verify.cpp:2189`), one launch less per layer.
//!
//! The recorder calls `wait_cpu(ring)` and, one stamp later, `copy_cpu_rows(rows, dec_batch)`. With the switch on,
//! `wait_cpu` launches nothing and keeps the ring (`ffn_defer_wait_m`); the copy then records ONE launch of
//! `leleka_verify_wait_copy_rows` (`sm120_wait_copy_rows.cu`): the grid of the copy it replaces (`tokens x k` blocks of
//! 128 threads), thread 0 of every block polls flag M for `ring` and fences, then the block copies its row exactly as
//! `chain_copy_rows_from_mapped_kernel` does. The poll topology and its memory ordering are argued in the `.cu`.
//! Only the rows kernel (`dec_batch`, always true in mode 17) is folded; the flat copy of a non-`dec_batch` policy
//! refuses the recording by name instead of silently recording the unfolded pair under the name of the switch.
use super::ffn::FfnSwitches;
use super::{A, AssetSpec, Error, Launch, LaunchExtent, OriginalVerifyWindowOps, Result, Rows};

pub(crate) const E_WAIT_COPY_ROWS: &str = "leleka_verify_wait_copy_rows";
/// Index of flag M (the CPU leg's rows are in the mapped buffer) in the mapped flag bank.
const FLAG_M: usize = 10;
/// Index of the mapped buffer of the CPU leg's partial outputs.
const CPU_ROWS: usize = 13;
/// Threads of a row block (the block of the copy it replaces).
const ROW_BLOCK_THREADS: u32 = 128;
/// Sleep between two polls of every block but block 0, in ns. 100 is the sleep of `verify_wait_flag_ge_kernel`, so the
/// first measurement is upstream's fold; a larger value is the knob against PCIe read traffic of the pollers (see the
/// `.cu`) and needs no PTX rebuild.
const FOLLOWER_POLL_SLEEP_NS: i32 = 100;
const ROW_ALIGN: u64 = 16;
const NEEDS_ROWS_KERNEL: &str =
    "Original verifier window: LELEKA_SM120_WAIT_M_ROWS folds the rows kernel only (dec_batch), not the flat copy";

/// `sm120_wait_copy_rows.cu` (nvcc 13.2.86, `--fmad=true --ftz=false`); plan entry in
/// `scripts/gpu-bringup/extra-seal-plan.json` (group `sm120-decode`).
pub(crate) static WAIT_COPY_ROWS: AssetSpec = AssetSpec {
    name: "sm120_wait_copy_rows.ptx",
    ptx: concat!(include_str!("../../sm120_wait_copy_rows.ptx"), "\0").as_bytes(),
    sha: [
        248, 179, 63, 32, 217, 130, 188, 199, 138, 72, 18, 113, 46, 109, 236, 252, 206, 222, 204, 192, 196, 252, 209,
        143, 153, 7, 79, 143, 182, 106, 7, 0,
    ],
    entries: &[E_WAIT_COPY_ROWS],
    unsealed: "Original verifier asset unsealed: sm120_wait_copy_rows.ptx (WAIT_M_ROWS flag wait + CPU rows copy)",
};

/// The assets the window preloads before capture (none when `WAIT_M_ROWS` is off).
pub(super) fn assets(ffn: FfnSwitches) -> Vec<&'static AssetSpec> {
    if ffn.wait_m_rows { vec![&WAIT_COPY_ROWS] } else { Vec::new() }
}

/// What one folded launch needs: the addresses of the copy it replaces, flag M and the ring it waits for.
#[derive(Clone, Copy, Debug)]
pub(super) struct WaitCopySite {
    pub parts: u64,
    pub mapped: u64,
    pub flag: u64,
    pub hit_rows: u64,
    pub hit_count: u64,
    pub ring: u32,
    /// `tokens x k`: one block per row of `parts`.
    pub row_blocks: u32,
    /// Float4 per row (`n_embd / 4`).
    pub row_quads: usize,
}

/// The ONE launch that replaces `verify_wait_flag_ge_kernel` + `chain_copy_rows_from_mapped_kernel`.
pub(super) fn wait_copy_rows_launch(site: WaitCopySite) -> Result<Launch> {
    if site.row_quads == 0 || !site.parts.is_multiple_of(ROW_ALIGN) || !site.mapped.is_multiple_of(ROW_ALIGN) {
        return Err(Error::InvalidQwenShape);
    }
    let args = vec![
        A::P(site.parts),
        A::P(site.mapped),
        A::I64(site.row_quads as i64),
        A::P(site.hit_rows),
        A::P(site.hit_count),
        A::P(site.flag),
        A::I32(site.ring as i32),
        A::I32(FOLLOWER_POLL_SLEEP_NS),
    ];
    let extent = LaunchExtent::new([site.row_blocks, 1, 1], [ROW_BLOCK_THREADS, 1, 1], 0);
    Launch::new(&WAIT_COPY_ROWS, E_WAIT_COPY_ROWS, extent, args)
}

/// Keep the ring of the wait; a second wait before the copy would lose the first one, so it is refused.
fn defer(slot: &mut Option<u32>, ring: u32) -> Result<()> {
    if slot.is_some() {
        return Err(Error::InvalidQwenShape);
    }
    *slot = Some(ring);
    Ok(())
}
/// The ring of the deferred wait; a copy with no wait before it would copy rows nobody waited for, so it is refused.
fn take_deferred(slot: &mut Option<u32>) -> Result<u32> {
    slot.take().ok_or(Error::InvalidQwenShape)
}

impl OriginalVerifyWindowOps<'_, '_, '_> {
    /// Remember the ring of the wait on flag M; the copy of the CPU rows waits for it.
    pub(super) fn ffn_defer_wait_m(&mut self, ring: u32) -> Result<()> {
        defer(&mut self.wait_m_ring, ring)
    }
    /// Wait on flag M (the deferred ring) and copy the CPU rows of `rows` as one launch.
    pub(super) fn ffn_wait_rows(&mut self, rows: Rows, only_cpu_hits: bool) -> Result<()> {
        let ring = take_deferred(&mut self.wait_m_ring)?;
        if !only_cpu_hits {
            return Err(Error::InvalidDriverValue(NEEDS_ROWS_KERNEL));
        }
        let site = self.wait_copy_site(rows, ring)?;
        self.launch(vec![wait_copy_rows_launch(site)?])
    }
    /// The addresses of `copy_cpu_rows`'s rows kernel, plus flag M.
    fn wait_copy_site(&self, rows: Rows, ring: u32) -> Result<WaitCopySite> {
        let g = self.geometry();
        let layout = self.plan();
        let (first, bytes) = (rows.begin * g.k * g.n * 4, rows.len() * g.k * g.n * 4);
        Ok(WaitCopySite {
            parts: self.journal().address("parts", first, bytes)?,
            mapped: self.journal().physical.mapped_address(CPU_ROWS, first, bytes)?,
            flag: self.mapped_flag(FLAG_M)?,
            hit_rows: self.plan_word(rows.group, layout.dst)?,
            hit_count: self.plan_word(rows.group, layout.counts + 1)?,
            ring,
            row_blocks: (rows.len() * g.k) as u32,
            row_quads: g.n / 4,
        })
    }
}

#[cfg(test)]
#[path = "../../original_verify_window_ops/wait_rows/tests.rs"]
mod tests;
