//! The host plan of one routed layer: the experts in use, their row counts and the row/slot maps, built from the
//! routed ids the device wrote. The ids are validated here: in range and no repeat within a row.

use super::moe_widths::{MAX_EXPERTS, MoeWidths};
use crate::{Error, Result};

/// The host plan of one routed layer: experts in use, their row counts and the row/slot maps.
pub(super) struct RoutePlan {
    pub(super) order: Vec<u32>,
    pub(super) counts: Vec<u32>,
    pub(super) source_rows: Vec<u32>,
    pub(super) slot_map: Vec<i32>,
}

/// Validates the routed ids of `t` rows (in range, no repeat per row) and builds the per-expert layout of the rows.
pub(super) fn route_plan(raw: &[u8], t: usize, m: MoeWidths) -> Result<RoutePlan> {
    if !m.is_trackable() || raw.len() != m.route_bytes(t) {
        return Err(Error::InvalidQwenShape);
    }
    let counts = count_routes(raw, m)?;
    let (source_rows, slot_map) = place_routes(raw, &counts, (t, m.used))?;
    let mut order = Vec::new();
    let mut actual_counts = Vec::new();
    order.try_reserve_exact(m.experts).map_err(|_| Error::HostAllocation)?;
    actual_counts.try_reserve_exact(m.experts).map_err(|_| Error::HostAllocation)?;
    for (id, count) in counts.iter().copied().enumerate() {
        if count > 0 {
            order.push(id as u32);
            actual_counts.push(count);
        }
    }
    Ok(RoutePlan { order, counts: actual_counts, source_rows, slot_map })
}

/// How many rows route to each expert; an id out of range or repeated within a row is an error.
fn count_routes(raw: &[u8], m: MoeWidths) -> Result<Vec<u32>> {
    let mut counts = Vec::new();
    counts.try_reserve_exact(m.experts).map_err(|_| Error::HostAllocation)?;
    counts.resize(m.experts, 0u32);
    for row in raw.chunks_exact(m.used * 4) {
        let mut seen = [0u64; MAX_EXPERTS / 64];
        for word in row.as_chunks::<4>().0 {
            let id = i32::from_le_bytes(*word);
            if !(0..m.experts as i32).contains(&id) {
                return Err(Error::InvalidDriverValue("Original routed ID"));
            }
            let id = id as usize;
            let bit = 1u64 << (id % 64);
            if seen[id / 64] & bit != 0 {
                return Err(Error::InvalidDriverValue("Original duplicate routed ID"));
            }
            seen[id / 64] |= bit;
            counts[id] += 1;
        }
    }
    Ok(counts)
}

/// Row `p` of the expert-major order is the source row of the `p`-th (expert, row) pair; `slot_map` inverts it.
fn place_routes(raw: &[u8], counts: &[u32], (t, used): (usize, usize)) -> Result<(Vec<u32>, Vec<i32>)> {
    let mut cursor = Vec::new();
    cursor.try_reserve_exact(counts.len()).map_err(|_| Error::HostAllocation)?;
    let mut next = 0usize;
    for count in counts {
        cursor.push(next);
        next += *count as usize;
    }
    let mut source_rows = Vec::new();
    source_rows.try_reserve_exact(t * used).map_err(|_| Error::HostAllocation)?;
    source_rows.resize(t * used, 0);
    let mut slot_map = Vec::new();
    slot_map.try_reserve_exact(t * used).map_err(|_| Error::HostAllocation)?;
    for (i, word) in raw.as_chunks::<4>().0.iter().enumerate() {
        let id = i32::from_le_bytes(*word) as usize;
        let p = cursor[id];
        cursor[id] += 1;
        slot_map.push(p as i32);
        source_rows[p] = (i / used) as u32;
    }
    Ok((source_rows, slot_map))
}
