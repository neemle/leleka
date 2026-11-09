//! The decode assembly as the stack keeps it between requests (`LELEKA_DECODE_GRAPH_REUSE`, ledger row Q7).
//!
//! `lend` and `take_back` are the journal's owner loan (`OriginalVerifyQsaJournal::lend` / `take_back`): the twelve QSA
//! owners go home to the prompt executor and come back for the next request, and the journal refuses owners at other
//! addresses than the graphs bound. `park` and `rearm` are the verify bank's: until `OriginalVerifier` has them (the
//! speed session's part of the feature) both refuse, so a kept assembly is retired at once and every request records
//! its graphs, exactly as with the switch off. When the bank has them, only these two bodies change.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::original_serve_stack::decode_graph_reuse::HeldAssembly;

impl<'a, 'ctx> HeldAssembly<OriginalVerifiedBase<'ctx>, QsaOwners<'ctx>> for DecodeResources<'a, 'ctx> {
    /// `OriginalVerifier::park` (drain both streams, wait a pending commit): not there yet.
    fn park(&mut self) -> bool {
        false
    }

    fn lend(&mut self) -> Option<QsaOwners<'ctx>> {
        let (indices, mapped) = self.qsa.lend().ok()?;
        place_owners(self.slots, indices, mapped)
    }

    fn take_back(&mut self, owners: QsaOwners<'ctx>) -> std::result::Result<(), QsaOwners<'ctx>> {
        if !owners_at(&owners, &self.slots) {
            return Err(owners);
        }
        let Ok((indices, mapped)) = split_slots(owners) else { return Err(std::array::from_fn(|_| None)) };
        match self.qsa.take_back((indices, mapped)) {
            Ok(()) => Ok(()),
            Err((_, (indices, mapped))) => Err(place_owners(self.slots, indices, mapped).unwrap_or_else(none_owners)),
        }
    }

    /// `OriginalVerifier::rearm` (reseed the canonical image and the PLE history in place, reset the window state and
    /// the flags): not there yet.
    fn rearm(&mut self, _seed: &OriginalVerifiedBase<'ctx>) -> bool {
        false
    }
}

fn none_owners<'ctx>() -> QsaOwners<'ctx> {
    std::array::from_fn(|_| None)
}

/// The owners are present at exactly `slots`.
fn owners_at(owners: &QsaOwners<'_>, slots: &[usize; 12]) -> bool {
    owners.iter().enumerate().filter(|(_, owner)| owner.is_some()).map(|(slot, _)| slot).eq(slots.iter().copied())
}

/// The twelve present owners, in slot order, as the journal takes them.
fn split_slots<'ctx>(
    owners: QsaOwners<'ctx>,
) -> std::result::Result<([OriginalQsaResidentIndex<'ctx>; 12], [OriginalQsaMappedJournal<'ctx>; 12]), ()> {
    let (mut indices, mut mapped) = (Vec::with_capacity(12), Vec::with_capacity(12));
    for (index, kv) in owners.into_iter().flatten() {
        indices.push(index);
        mapped.push(kv);
    }
    match (indices.try_into(), mapped.try_into()) {
        (Ok(indices), Ok(mapped)) => Ok((indices, mapped)),
        _ => Err(()),
    }
}
