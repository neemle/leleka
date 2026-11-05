//! The digest of a source, computed through the port: the same function for every adapter.
use super::{WeightError, WeightSource};
use sha2::{Digest, Sha256};

/// SHA-256 of the whole source. A resident source is hashed in place; a positional one is read through `scratch`
/// (the caller's bounded buffer, never larger than the caller chose), so no copy of the model is made.
pub fn sha256_of<S: WeightSource + ?Sized>(
    source: &S,
    scratch: &mut [u8],
) -> Result<[u8; 32], WeightError> {
    let mut digest = Sha256::new();
    source
        .region(0..source.len())?
        .for_each_chunk(scratch, |piece| digest.update(piece))?;
    Ok(digest.finalize().into())
}
