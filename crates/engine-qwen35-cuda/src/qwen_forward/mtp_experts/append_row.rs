//! Moved out of the parent module by STRA-338: fn append_row.

#[allow(unused_imports)]
use super::*;

pub(super) fn append_row(tile: &mut S2Tile, row: &[u8]) -> Result<()> {
    for block in row.as_chunks::<18>().0 {
        let half = u16::from_le_bytes([block[0], block[1]]);
        if half & 0x7c00 == 0x7c00 {
            return Err(Error::NonFinite);
        }
        tile.scales.extend_from_slice(&block[..2]);
        tile.codes.extend_from_slice(&block[2..]);
    }
    Ok(())
}
