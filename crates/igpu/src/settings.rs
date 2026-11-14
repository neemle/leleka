//! The only place of this crate that reads the process environment: the operator's experiment hooks, as typed values.

/// `LELEKA_IGPU_MOE_TILE=TMxTN`: the tile of the expert kernel; `None` when unset or malformed.
pub(crate) fn moe_tile() -> Option<(u32, u32)> {
    let text = std::env::var("LELEKA_IGPU_MOE_TILE").ok()?;
    let (rows, columns) = text.split_once('x')?;
    Some((rows.parse().ok()?, columns.parse().ok()?))
}
