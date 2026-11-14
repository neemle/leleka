//! Layout of the Original ring state buffer: StateLayout sizes and offsets the 12 regions (resident or windowed)
//! for a draft width, with the 16-byte alignment helper a16 and the total byte size.

use super::{Error, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, Result, StateLayout};

pub(super) fn a16(n: usize) -> Result<usize> {
    n.checked_add(15).map(|n| n & !15).ok_or(Error::InvalidSize)
}
impl StateLayout {
    pub(in super::super) fn new(t: usize, resident: bool) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let slots = if resident { MTP_ORIGINAL_MAX_CELLS / 4 } else { (MTP_ORIGINAL_WINDOW + 4 * t + 64).div_ceil(4) };
        let pooled = if resident { MTP_ORIGINAL_MAX_CELLS / 4 + 2 } else { 2 };
        let sizes = Self::region_sizes(slots, pooled);
        let mut offsets = [0; 12];
        let mut used = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = used;
            used = a16(used.checked_add(n).ok_or(Error::InvalidSize)?)?;
        }
        // qsa_state_bytes adds pool padding64 + four16 cursor allowances,
        // block_pos16 and counts/status16+16; Cursor's actual spans stay exact.
        let bytes = a16(slots * 4224 + 128 + 65536 * 4 + 1536 + 512 + pooled * 512 + 16 + 32 + 96)?
            .checked_add(256)
            .ok_or(Error::InvalidSize)?;
        if used > bytes {
            return Err(Error::InvalidSize);
        }
        Ok(Self { sizes, offsets, bytes, slots, resident })
    }
    // Literal qsa_state_init, INT8, without_key=false, share_rope!=nullptr.
    fn region_sizes(slots: usize, pooled: usize) -> [usize; 12] {
        [
            slots * 2048,
            slots * 2048,
            slots * 64,
            slots * 64,
            65536 * 4,
            3 * 128 * 4,
            128 * 4,
            pooled * 128 * 4,
            4,
            16,
            4,
            24 * 4,
        ]
    }
}
