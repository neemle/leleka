//! KV streaming planner arithmetic: size of the residency map, the kv_plan mode choice (resident, ring, streamed),
//! QSA state and host-copy byte sizes, and the guards of a resolve call.

use super::{
    CTL_INTS, KV_RESIDENT_MIN, KvFormat, KvPlan, PlanSwitches, QsaShapes, RT, STEP_BYTES, StreamError, StreamFormat,
    StreamMode, kv_block_bytes, kv_pool_bytes,
};


/// `kv_stream_map_bytes`: five per-slot int arrays plus the control block.
pub const fn map_bytes(n_slots: u64) -> u64 {
    n_slots * 4 * 5 + CTL_INTS as u64 * 4
}

/// `kv_plan` of `layer.cpp`. `ring_cells < 0` forces a fully resident state, `> 0` is the drafter's ring.
pub fn kv_plan(s: &QsaShapes, max_cells: i64, ring_cells: i64, kv_resident: i64, sw: PlanSwitches) -> KvPlan {
    let ps = s.page_size;
    let pages = (max_cells + ps - 1) / ps;
    let mut p = KvPlan { mode: StreamMode::Resident, pages, slots: pages, pooled_rows: max_cells / s.idx_block + 2 };
    if kv_resident <= 0 || ring_cells < 0 {
        return p;
    }
    if if ring_cells > 0 { sw.ring_off } else { sw.main_off } {
        return p;
    }
    if ring_cells > 0 {
        let r = (ring_cells + ps - 1) / ps;
        if r < pages {
            p.mode = StreamMode::Ring;
            p.slots = r;
            p.pooled_rows = 2; // the drafter has no indexer
        }
    } else {
        let r = (kv_resident.max(KV_RESIDENT_MIN) + ps - 1) / ps;
        if r < pages {
            p.mode = StreamMode::Streamed;
            p.slots = r;
        }
    }
    p
}

pub(super) fn align16(n: u64) -> u64 {
    (n + 15) & !15
}

/// The cell counts a QSA state is sized from: `max_cells`, the drafter's `ring_cells` (`<= 0`: not a ring) and
/// `kv_resident` (`<= 0`: fully resident).
#[derive(Clone, Copy, Debug)]
pub struct StateCells {
    pub max_cells: i64,
    pub ring_cells: i64,
    pub kv_resident: i64,
}

/// `qsa_state_bytes(g, max_cells, with_rope, ring_cells)` of one QSA layer for `format`. `ring` selects the
/// drafter's state (`ring_cells > 0`): K8V4 does not apply to it (the drafter is plain INT8), the other globals do.
pub fn qsa_state_bytes(s: &QsaShapes, format: KvFormat, cells: StateCells, with_rope: bool, sw: PlanSwitches) -> u64 {
    let StateCells { max_cells, ring_cells, kv_resident } = cells;
    let p = kv_plan(s, max_cells, ring_cells, kv_resident, sw);
    // g_kv_hybrid && ring_cells <= 0 selects the hybrid pool; a ring state under k8v4 is INT8 (mtp.cpp)
    let pool_format = if format == KvFormat::K8V4 && ring_cells > 0 { KvFormat::Int8 } else { format };
    let mut n = kv_pool_bytes(pool_format, s, p.slots as u64) + 4 * 16;
    n += p.pages as u64 * 4; // page_table
    if p.mode == StreamMode::Streamed {
        n += map_bytes(p.slots as u64) + 6 * 16; // the residency map
    }
    n += (s.idx_block as u64 - 1) * s.idx_dim as u64 * 4; // tail
    n += s.idx_dim as u64 * 4; // dead
    n += p.pooled_rows as u64 * s.idx_dim as u64 * 4; // pooled
    n += 16; // block_pos
    if with_rope {
        n += max_cells as u64 * (s.n_rot as u64 / 2) * 4 * 2; // cos + sin tables
    }
    n += STEP_BYTES + 16; // counts and aligned attention status
    n += s.n_head as u64 * 4; // pos_dev
    align16(n) + 256
}

/// Pinned host bytes of one streamed or ring state's copy (`pages * kv_block_bytes + 4 * 256`).
pub fn host_copy_bytes(s: &QsaShapes, format: KvFormat, pages: i64) -> Option<u64> {
    let sf = StreamFormat::of(format)?;
    Some(pages as u64 * kv_block_bytes(s, sf) + 4 * 256)
}

/// The host guards of `kv_stream_resolve`.
pub fn check_resolve(s: &QsaShapes, n_slots: i64, n_q: i64, cap: i64) -> Result<(), StreamError> {
    if s.n_head_kv * s.page_size * (s.head_dim / crate::kv_q8::KV_Q8_GROUP as i64) * 2 % 16 != 0 {
        return Err(StreamError::ScaleRunAlignment);
    }
    if n_slots < RT as i64 {
        return Err(StreamError::TooFewSlots);
    }
    // n_slots "must hold the distinct blocks of one call (n_q x (cap / page_size + 2))"
    if n_slots < n_q * (cap / s.page_size + 2) {
        return Err(StreamError::CallTooLarge);
    }
    Ok(())
}
