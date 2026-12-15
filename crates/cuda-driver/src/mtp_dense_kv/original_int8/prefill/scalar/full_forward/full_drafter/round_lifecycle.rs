//! Remaining public MtpDrafter lifecycle from core/mtp.cpp608..850.
//!
//! Register ONLY as a private child of mtp_original_full_drafter. That placement
//! permits access to the real drafter/scalar/ring ancestors, without exposing
//! their physical addresses or inventing a loaded actor. Numerical graph bodies,
//! loader, settings, sampler and SessionState are existing owners.
//!
//! PrefillPlan below is scheduling/records data, NEVER a KV completion. Existing
//! scalar::record is separately callable, but has documented transport gaps: it
//! returns early for all-skipped groups, preallocates records to prompt_cap, and
//! restores/materializes canonical snapshots. This file does not relabel those
//! differences as literal public prefill parity.
use super::{
    CompletedOriginalMtpDraft, Error, FM, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot, MtpOriginalInt8,
    MtpOriginalRingResources, OriginalMtpDrafter, PAGE_BYTES, Rc, Result, combine,
};

/// Range and wrapping copies are derived only from the admitted actual ring.
/// PRIVATE fields deliberately prevent externally manufactured resume plans.
struct OriginalMtpResumePlan {
    begin: usize,
    end: usize,
    slots: usize,
}

mod original_mtp_drafter;
mod public_draft_output_copy;
