//! Moved out of the parent module by STRA-338: fn slot.

#[allow(unused_imports)]
use super::*;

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
