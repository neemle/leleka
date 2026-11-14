//! Parent of the GDN journal of the verify window: shares the imports of its submodules (window geometry, fused step,
//! logits scan, stage and commit, launch plumbing) so each one stays a single responsibility.

use super::{
    ASSET, ASSET_SHA, Arg, Command, Context, DeviceBuffer, EPS, Error, LAYER_BYTES, Module, OriginalCapture,
    OriginalGraphResources, OriginalVerifyBank, OriginalVerifyGdnJournal, OriginalVerifyGdnStage,
    OriginalVerifyGeometry, OriginalVerifyGraphResources, OriginalVerifyResources, OriginalVerifyWindow, QSA_ASSET,
    QSA_ASSET_SHA, Rc, Result, STATE_WORDS, admit, chain, check_commands, combine, command, draft, finite_verdict,
    handle, kernels, poison, profile, resources, sealed_asset, transport, zero,
};

mod original_verify_window;
mod verify_gdn_fused_step;
mod verify_gdn_journal_ladder_logits_scan;
mod verify_gdn_journal_stage_and_commit;
mod verify_gdn_journal_window_launches;
pub(crate) use original_verify_window::verify_assets_sealed;
