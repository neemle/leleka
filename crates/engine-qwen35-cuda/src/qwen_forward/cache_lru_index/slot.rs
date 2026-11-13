//! Functions: `slot`.
//! Split out of `cache_lru_index` to keep its files under the line limit.

use super::{Error, MAX_KEYS, MoeWeightDescriptor, PER_LAYER, Result};

pub(super) fn slot(key: MoeWeightDescriptor) -> Result<usize> {
    let layer = usize::try_from(key.layer).map_err(|_| Error::Overflow)?;
    if layer >= MAX_KEYS / PER_LAYER {
        return Err(Error::InvalidDimension);
    }
    let within = match key.expert {
        Some(expert) if expert < 512 && key.role < 3 => expert as usize * 3 + key.role as usize,
        None if key.role < 4 => 512 * 3 + key.role as usize,
        _ => return Err(Error::InvalidDimension),
    };
    Ok(layer * PER_LAYER + within)
}
