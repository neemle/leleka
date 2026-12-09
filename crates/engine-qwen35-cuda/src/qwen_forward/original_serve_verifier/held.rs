//! The decode assembly as the stack keeps it between requests (`LELEKA_DECODE_GRAPH_REUSE`, ledger row Q7).
//!
//! `lend` and `take_back` are the journal's owner loan (`OriginalVerifyQsaJournal::lend` / `take_back`): the twelve QSA
//! owners go home to the prompt executor and come back for the next request, and the journal refuses owners at other
//! addresses than the graphs bound. `park` and `rearm` are the verify bank's (`OriginalVerifier::park` / `rearm`):
//! drain at the end of a request, reseed the canonical GDN image and the PLE history in place and reset the window
//! state at the start of the next. Every refusal or error answers `false` / `None`, and the policy then retires the
//! assembly and records a new one: a kept assembly is never used after anything unexpected.

use super::{
    DecodeResources, ModelBinding, OriginalQsaMappedJournal, OriginalQsaResidentIndex, OriginalVerifiedBase, QsaOwners,
    gdn_layer_priors, place_owners,
};
use crate::qwen_forward::original_serve_stack::decode_graph_reuse::HeldAssembly;
use leleka_cuda_driver::OriginalVerifyRearm;

/// What the next request re-arms the kept assembly with: the model (for the layer order) and the session's priors.
pub(in crate::qwen_forward) struct RearmSeed<'x, 'ctx> {
    pub(in crate::qwen_forward) binding: &'x ModelBinding,
    pub(in crate::qwen_forward) base: &'x OriginalVerifiedBase<'ctx>,
}

impl<'x, 'ctx> HeldAssembly<RearmSeed<'x, 'ctx>, QsaOwners<'ctx>> for DecodeResources<'ctx> {
    fn park(&mut self) -> bool {
        self.verifier.park().is_ok()
    }

    fn lend(&mut self) -> Option<QsaOwners<'ctx>> {
        self.lend_owners()
    }

    fn take_back(&mut self, owners: QsaOwners<'ctx>) -> std::result::Result<(), QsaOwners<'ctx>> {
        if !owners_at(&owners, &self.slots) {
            return Err(owners);
        }
        let Ok((indices, mapped)) = split_slots(owners) else { return Err(none_owners()) };
        match self.qsa.take_back((indices, mapped)) {
            Ok(()) => Ok(()),
            Err((_, (indices, mapped))) => Err(place_owners(self.slots, indices, mapped).unwrap_or_else(none_owners)),
        }
    }

    fn rearm(&mut self, seed: &RearmSeed<'x, 'ctx>) -> bool {
        let Ok(priors) = gdn_layer_priors(seed.binding, seed.base) else { return false };
        let Some(ple) = seed.base.ple.as_ref() else { return false };
        let states: Vec<&[f32]> = priors.iter().map(|p| p.values()).collect();
        let histories: Vec<&[f32]> = priors.iter().map(|p| p.history()).collect();
        let rearm = OriginalVerifyRearm { gdn_states: &states, gdn_histories: &histories, ple_history: ple.history() };
        self.verifier.rearm(rearm).is_ok()
    }
}

impl<'ctx> DecodeResources<'ctx> {
    /// The twelve QSA owners out of the journal and into the executor's slots, the assembly kept.
    pub(in crate::qwen_forward) fn lend_owners(&mut self) -> Option<QsaOwners<'ctx>> {
        let (indices, mapped) = self.qsa.lend().ok()?;
        place_owners(self.slots, indices, mapped)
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
