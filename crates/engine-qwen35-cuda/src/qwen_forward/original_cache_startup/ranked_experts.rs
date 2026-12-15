//! The STRP profile of the expert cache: the (layer, expert) pairs in rank order, read from a file or computed.

use super::{Error, Result};
use crate::model_binding::weight_binding::{ModelBinding, RoutedShape};
use std::{fs::File, io::Read, path::Path};

pub(crate) struct OriginalRankedExperts {
    pairs: Vec<(u16, u16)>,
    #[cfg(test)]
    requested_slots: u32,
}
impl OriginalRankedExperts {
    /// Original ignores the version and trailing bytes, and preserves order
    /// and duplicate pairs. A different topology is refused before any fill.
    pub(crate) fn read(path: &Path, binding: &ModelBinding) -> Result<Self> {
        let mut file = File::open(path).map_err(|_| Error::InputRead)?;
        let (layers, experts, _requested, count) = read_header(&mut file, binding)?;
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(count as usize).map_err(|_| Error::InputAllocation)?;
        for _ in 0..count {
            pairs.push(read_pair(&mut file, layers, experts)?);
        }
        Ok(Self {
            pairs,
            #[cfg(test)]
            requested_slots: _requested,
        })
    }
    pub(crate) fn pairs(&self) -> &[(u16, u16)] {
        &self.pairs
    }
    #[cfg(test)]
    pub(crate) fn requested_slots(&self) -> u32 {
        self.requested_slots
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
    /// Every routed expert of the model, layer by layer in expert order: the rank of a placement that keeps them all
    /// (the order follows the file, so the load reads it forwards).
    pub(crate) fn all(shape: RoutedShape) -> Self {
        Self::first(shape, shape.layers * shape.experts)
    }
    /// The first `resident` experts of the computed placement order (`leleka_model_profile::placement_order`): all of
    /// them layer by layer, else one expert of every layer in turn so each layer keeps an equal share.
    pub(crate) fn first(shape: RoutedShape, resident: usize) -> Self {
        let pairs = leleka_cuda_driver::placement_order(shape.layers, shape.experts, resident);
        Self {
            #[cfg(test)]
            requested_slots: pairs.len() as u32,
            pairs,
        }
    }
}

/// (layers, experts, requested slots, pair count) of a STRP header that matches the binding.
fn read_header(file: &mut File, binding: &ModelBinding) -> Result<(u32, u32, u32, u32)> {
    let mut header = [0u8; 24];
    file.read_exact(&mut header).map_err(|_| Error::InputRead)?;
    if &header[..4] != b"STRP" {
        return Err(Error::IdentityMismatch);
    }
    let word = |at| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
    let (layers, experts, want, count) = (word(8), word(12), word(16), word(20));
    if layers != binding.layer_count() || experts as usize != binding.routed_shape().experts || count > want {
        return Err(Error::InvalidDimension);
    }
    Ok((layers, experts, want, count))
}
fn read_pair(file: &mut File, layers: u32, experts: u32) -> Result<(u16, u16)> {
    let mut raw = [0u8; 4];
    file.read_exact(&mut raw).map_err(|_| Error::InputRead)?;
    let pair = (u16::from_le_bytes([raw[0], raw[1]]), u16::from_le_bytes([raw[2], raw[3]]));
    if u32::from(pair.0) >= layers || u32::from(pair.1) >= experts {
        return Err(Error::InvalidDimension);
    }
    Ok(pair)
}
