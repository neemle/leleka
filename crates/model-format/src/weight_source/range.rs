//! A `WeightSource` as the `RangeSource` the KAR level staging reads through, with the refusals of
//! `KarInspection::read_exact_at`: a range outside the source, and a source whose length changed since it was opened.
use super::{WeightError, WeightSource};
use crate::{kar::KarError, kar_levels::RangeSource};

/// Borrow `source` for `stage_window`: the packet is the caller's staging buffer, filled from the single backing store.
pub struct WeightRange<'a, S: ?Sized>(pub &'a S);

impl<S: WeightSource + ?Sized> RangeSource for WeightRange<'_, S> {
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), KarError> {
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or(KarError::Range("weight read range overflows"))?;
        let region = self.0.region(offset..end).map_err(refusal)?;
        if self.0.live_len().map_err(refusal)? != self.0.len() {
            return Err(KarError::Integrity("weight source length changed"));
        }
        region.read_at(0, out).map_err(refusal)
    }
}

fn refusal(error: WeightError) -> KarError {
    match error {
        WeightError::Range => KarError::Range("weight read range exceeds the source"),
        WeightError::Io(kind) => KarError::Io(kind.into()),
    }
}
