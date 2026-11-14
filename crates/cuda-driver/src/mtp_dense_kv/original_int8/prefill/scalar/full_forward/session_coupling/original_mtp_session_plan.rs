//! OriginalMtpSessionPlan: the pure geometry of the MTP session (ring cells, attention capacity, page counts, rope and
//! canonical host bytes) computed from the primary shape, plus its read accessors; allocates nothing.

use super::{Error, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, OriginalMtpSessionPlan, Result};

impl OriginalMtpSessionPlan {
    /// Pure literal mtp.cpp208–247 geometry; no allocation/canonical certificate.
    pub fn from_primary(max_cells: usize, k: usize, max_t: usize, window: i64) -> Result<Self> {
        if max_cells == 0 || max_cells > i32::MAX as usize || k != 10 || !(1..=8).contains(&max_t) {
            return Err(Error::InvalidQwenShape);
        }
        let w = if window > 0 && (window as u64) < max_cells as u64 { window as usize } else { 0 };
        Self::sized(max_cells, k, max_t, w)
    }
    fn sized(max_cells: usize, k: usize, max_t: usize, w: usize) -> Result<Self> {
        let ring_cells = if w == 0 { 0 } else { w.checked_add(4 * max_t + 64).ok_or(Error::InvalidSize)? };
        let cap = if w > 0 { w } else { max_cells }.checked_add(63).ok_or(Error::InvalidSize)? / 64 * 64;
        let pages = max_cells.div_ceil(4);
        let rope = max_cells.checked_mul(32 * 4).ok_or(Error::InvalidSize)?;
        let host = pages.checked_mul(4224).and_then(|n| n.checked_add(4 * 256)).ok_or(Error::InvalidSize)?;
        Ok(Self {
            max_cells,
            experts_per_token: k,
            max_t,
            window: w,
            ring_cells,
            attention_capacity: cap,
            page_count: pages,
            ring_slots: if ring_cells > 0 { ring_cells.div_ceil(4) } else { pages },
            resident_slots: pages,
            shared_rope_bytes: rope,
            canonical_host_bytes: host,
        })
    }
    pub fn max_cells(&self) -> usize {
        self.max_cells
    }
    pub fn experts_per_token(&self) -> usize {
        self.experts_per_token
    }
    pub fn max_t(&self) -> usize {
        self.max_t
    }
    pub fn window(&self) -> usize {
        self.window
    }
    pub fn ring_cells(&self) -> usize {
        self.ring_cells
    }
    pub fn attention_capacity(&self) -> usize {
        self.attention_capacity
    }
    pub fn page_count(&self) -> usize {
        self.page_count
    }
    pub fn ring_slots(&self) -> usize {
        self.ring_slots
    }
    pub fn resident_slots(&self) -> usize {
        self.resident_slots
    }
    pub fn shared_rope_bytes(&self) -> usize {
        self.shared_rope_bytes
    }
    pub fn canonical_host_bytes(&self) -> usize {
        self.canonical_host_bytes
    }
    /// Existing frozen bank is this literal geometry only. Do not silently price
    /// one max_cells and then run another arena or attention-capacity geometry.
    pub fn validate_existing_int8_bank(&self) -> Result<()> {
        if self.max_cells != MTP_ORIGINAL_MAX_CELLS || self.window != MTP_ORIGINAL_WINDOW {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
    pub fn validate_window(&self, first: usize, rows: usize) -> Result<()> {
        if rows == 0 || rows > self.max_t || first.checked_add(rows).is_none_or(|n| n > self.max_cells) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
