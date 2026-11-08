//! Loaded `strata::core::MtpDrafter` (mtp.hpp / mtp.cpp), child of
//! `original_mtp_actor`. It adopts the owners that load/bind produced and links
//! them to the header surface (`idle`, `device`, `kv_restore`, `set_*`,
//! `first_needed`, `draft`, `draft_first`, `set_draft_sampling`,
//! `set_draft_history`, `coupled`, `vram_bytes`).
//!
//! What it owns: the graph-owning `OriginalMtpDrafter` (which in turn owns the
//! capture stream, scalar-prefill graphs, mapped staging and the one scratch
//! arena), the retained weights over the RT banks, the coupled host policy and
//! the planned/admitted resource figures. What it does not own: the INT8 draft
//! ring. In the Rust port the ring is born from the same shared layout but is
//! the canonical state of the draft session (conversation snapshots restore it),
//! so every operation that touches it borrows it from that session.

use super::{ActorRefusal, DraftSettings};
use crate::original_mtp_bank::OriginalMtpLoadFailure;
use crate::original_mtp_coupled::{
    CoupledDraftHost, CoupledPreference, CoupledSetupReceipt, SetupDisposition, setup_disposition,
};
use crate::original_mtp_draft_head::OriginalMtpDraftHead;
use crate::original_mtp_loader::{CoupledPlan, KvPlan, OriginalMtpLoadPlan};
use crate::{
    AcceptedWindow, CompletedOriginalMtpDraft, Context, DraftOutput, DraftSampling, DraftTarget, Error,
    MtpInt8Snapshot, MtpOriginalInt8, OriginalMtpDrafter, OriginalMtpFullPolicy, OriginalMtpRetainedFullWeights,
    RepeatRowWindow, Result, SamplerParams,
};
use std::rc::Rc;

/// `vram_` bookkeeping: the Original adds every allocation of `load`/`bind` to
/// one counter. Here the figure is the context's own allocation ledger across
/// the assembly (ring, scratch arena, subset head, ...) plus the bytes of the
/// banks the caller loaded earlier (`preloaded_bytes`, taken from the bank
/// itself), so it cannot be asserted by a caller.
pub struct OriginalMtpLoadMeter {
    allocated: usize,
    device: i32,
}

/// Facts observed across one load; only `OriginalMtpLoadMeter::finish` makes one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpLoadEvidence {
    vram_bytes: u64,
    device: i32,
    draft_vocabulary: Option<usize>,
}

/// What `OriginalMtpActor::adopt` takes over from load and bind: the assembled drafter, the draft ring it was bound to
/// (only inspected) and the retained weights it reads.
pub struct OriginalMtpLoadedParts<'a, 'ctx> {
    pub drafter: OriginalMtpDrafter<'ctx>,
    pub ring: &'a MtpOriginalInt8<'ctx>,
    pub weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
}

/// The loaded owners `admit` checks against each other: the drafter (checked through `&mut`), the ring and weights.
struct LoadedOwners<'a, 'ctx> {
    drafter: &'a mut OriginalMtpDrafter<'ctx>,
    ring: &'a MtpOriginalInt8<'ctx>,
    weights: &'a OriginalMtpRetainedFullWeights<'ctx>,
}

pub struct OriginalMtpActor<'ctx> {
    // Field order is destructor order: the drafter (stream drain, graphs,
    // scratch and mapped owners) goes before the weights it reads.
    drafter: Option<OriginalMtpDrafter<'ctx>>,
    weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    context: &'ctx Context<'ctx>,
    settings: DraftSettings,
    plan: OriginalMtpLoadPlan,
    kv: KvPlan,
    coupled: Box<CoupledDraftHost>,
    disposition: SetupDisposition,
    device: i32,
    vram: u64,
    draft_vocabulary: Option<usize>,
}

#[path = "original_mtp_actor_loaded/inconsistent_fn.rs"]
mod inconsistent_fn;
#[allow(unused_imports)]
use inconsistent_fn::inconsistent;
#[allow(unused_imports)]
use inconsistent_fn::mismatch;
#[path = "original_mtp_actor_loaded/impl_drop_for_originalmtpactor.rs"]
mod impl_drop_for_originalmtpactor;
#[path = "original_mtp_actor_loaded/impl_originalmtpactor.rs"]
mod impl_originalmtpactor;
