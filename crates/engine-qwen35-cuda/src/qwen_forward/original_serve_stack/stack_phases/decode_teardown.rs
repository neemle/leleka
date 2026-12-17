//! The end of a decode phase: close the assembly and take the QSA owners back, or - with `LELEKA_DECODE_GRAPH_REUSE`
//! and a request that ended cleanly - park it, lend the owners home and keep it for the next request (ledger row Q7).

use super::decode_phase_steps::{QsaOwnerHome, QsaOwners, adopt_disassembled, release_mtp};
use super::{
    Context, DecodeGraphKey, DecodeResources, Ended, Error, GraphReuse, ModelBinding, MoeWeightCache,
    OriginalPromptExecutor, ServeFailure, disassemble, failure, operator_line, profile, vram_note,
};
use crate::qwen_forward::moe_weight_cache::SharedKeys;
use crate::qwen_forward::original_serve_host::HostOutcome;

/// What the end of a decode needs to keep the assembly for the next request (`LELEKA_DECODE_GRAPH_REUSE`).
struct Keep<'k, 'ctx> {
    reuse: &'k mut GraphReuse<DecodeResources<'ctx>>,
    key: DecodeGraphKey,
    moe: &'k MoeWeightCache<'ctx>,
    shared: &'k SharedKeys,
}

/// How the decode ended: the host's outcome and, when the assembly may be kept, what keeping it needs. `keep` is `None`
/// with the switch off and after a request that did not end cleanly.
pub(super) struct Ending<'k, 'ctx> {
    outcome: Option<HostOutcome>,
    keep: Option<Keep<'k, 'ctx>>,
}

impl<'k, 'ctx> Ending<'k, 'ctx> {
    /// The ending of a request: the assembly may be kept when `key` was taken (the switch is on) and the request
    /// `served` without an error.
    pub(super) fn of(
        outcome: Option<HostOutcome>,
        (key, served): (Option<DecodeGraphKey>, bool),
        reuse: &'k mut GraphReuse<DecodeResources<'ctx>>,
        (moe, shared): (&'k MoeWeightCache<'ctx>, &'k SharedKeys),
    ) -> Self {
        let keep = key.filter(|_| served).map(|key| Keep { reuse, key, moe, shared });
        Self { outcome, keep }
    }
}

/// A kept assembly goes away (a changed key, a refused re-arm, a reconfigure, the stack closing): the drafter lets go
/// of the bank it was bound to, and the shared experts are no longer protected. The caller then drops the assembly.
pub(super) fn retire_kept(
    executor: &mut OriginalPromptExecutor<'_>,
    binding: &ModelBinding,
    moe: &MoeWeightCache<'_>,
    broken: &mut Option<Error>,
) {
    release_mtp(executor, binding, broken);
    moe.unpin_window();
}

/// Whether a request that ended like this may leave its assembly for the next one: the ledger saw no inconsistency and
/// no window is left unpublished (its owners would need the rollback `adopt_qsa_owners` does only after a disassembly).
fn keepable(outcome: Option<HostOutcome>) -> bool {
    outcome.is_none_or(|o| !o.failed && !o.dirty)
}

/// What `keep_assembly` made of the assembly.
enum Kept<'ctx> {
    /// Parked, its owners lent home to the executor, held for the next request.
    Done,
    /// Not kept. `owners_home`: the owners were already handed back.
    Retire { resources: Box<DecodeResources<'ctx>>, owners_home: bool },
}

/// The owners go home to the executor; a failure marks the stack broken.
fn adopt_or_break<'ctx>(
    home: &mut QsaOwnerHome<'_, 'ctx>,
    owners: QsaOwners<'ctx>,
    broken: &mut Option<Error>,
) -> bool {
    let adopted = home.adopt(owners);
    if let Err(error) = adopted {
        broken.get_or_insert(error);
    }
    adopted.is_ok()
}

/// Try to keep the assembly of a request that ended cleanly: the drafter forgets the request but keeps the bank, the
/// shared experts are pinned, the verifier is parked and the QSA owners go home to the executor.
fn keep_assembly<'ctx>(
    keep: Keep<'_, 'ctx>,
    resources: DecodeResources<'ctx>,
    home: &mut QsaOwnerHome<'_, 'ctx>,
    broken: &mut Option<Error>,
) -> Kept<'ctx> {
    let Keep { reuse, key, moe, shared } = keep;
    let not_kept = |resources| Kept::Retire { resources: Box::new(resources), owners_home: false };
    if let Err(error) = home.executor.mtp_end_request_keep_bank(home.binding) {
        operator_line("end the MTP request", &failure(error));
        broken.get_or_insert(error);
        return not_kept(resources);
    }
    if moe.pin_for_window(shared).is_err() {
        return not_kept(resources);
    }
    match reuse.end(&key, resources, |owners| adopt_or_break(home, owners, broken)) {
        Ended::Kept => Kept::Done,
        Ended::Retire { assembly, owners_home } => {
            moe.unpin_window();
            Kept::Retire { resources: Box::new(assembly), owners_home }
        }
    }
}

/// The end of the decode phase: release the MTP drafter's bindings to this verifier's bank, close the verifier and
/// take the
/// physical QSA owners back at the session's lineage (an abandoned window is rolled back there). With
/// `LELEKA_DECODE_GRAPH_REUSE` and a clean request the assembly is kept instead (`keep_assembly`).
pub(super) fn teardown_decode<'ctx>(
    resources: DecodeResources<'ctx>,
    ending: Ending<'_, 'ctx>,
    mut home: QsaOwnerHome<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    broken: &mut Option<Error>,
) {
    let Ending { outcome, keep } = ending;
    let (resources, owners_home) = match keep.filter(|_| keepable(outcome)) {
        Some(keep) => {
            let p = profile::span("decode.keep");
            let kept = keep_assembly(keep, resources, &mut home, broken);
            drop(p);
            match kept {
                Kept::Done => return,
                Kept::Retire { resources, owners_home } => (*resources, owners_home),
            }
        }
        None => (resources, false),
    };
    close_assembly(resources, owners_home, home, context, broken);
    if outcome.is_some_and(|o| o.failed) {
        broken.get_or_insert(Error::IdentityMismatch);
    }
}

/// Release the drafter, close the verifier and take the QSA owners back (unless they are already home).
fn close_assembly<'ctx>(
    resources: DecodeResources<'ctx>,
    owners_home: bool,
    home: QsaOwnerHome<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    broken: &mut Option<Error>,
) {
    release_mtp(&mut *home.executor, home.binding, broken);
    // the card at the end of the decode phase, graph pools and all windows captured: the real low-water mark of a
    // request
    vram_note(context, "decode end before disassemble");
    let p = profile::span("decode.disassemble");
    if owners_home {
        let DecodeResources { verifier, qsa, .. } = resources;
        if let Err(error) = verifier.close() {
            // the owners are already home, so this line is the only trace the leg leaves: it has to carry the cause
            let lost = ServeFailure::from(error).in_phase("verifier.close");
            operator_line("close the verifier", &lost);
            broken.get_or_insert(lost.error);
        }
        drop(qsa);
        return;
    }
    let disassembled = disassemble(resources);
    drop(p);
    adopt_disassembled(disassembled, home, broken);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(failed: bool, dirty: bool, state_lag: bool) -> Option<HostOutcome> {
        Some(HostOutcome { failed, dirty, state_lag, position: 7 })
    }

    #[test]
    fn only_a_request_without_an_inconsistency_or_an_unpublished_window_leaves_its_assembly() {
        assert!(keepable(None));
        assert!(keepable(outcome(false, false, false)));
        assert!(keepable(outcome(false, false, true)), "a lagging prior is settled by the next request");
        assert!(!keepable(outcome(true, false, false)));
        assert!(!keepable(outcome(false, true, false)));
        assert!(!keepable(outcome(true, true, true)));
    }
}
