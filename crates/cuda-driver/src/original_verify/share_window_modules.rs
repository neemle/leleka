//! Parent of the verify bank files: opening the bank and canonical GDN, the bank staging, its physical resources and
//! the plan and window row accessors, with the imports they share.

use super::{
    ASSET, ASSET_SHA, Arg, CANONICAL_BYTES, Canonical, Cell, Command, Context, DeviceBuffer, DeviceRef, ENTRIES, Error,
    HISTORY_WORDS, LAYER_BYTES, MappedAllocation, Module, OriginalGraphResources, OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyGdnJournal, OriginalVerifyGdnWeights, OriginalVerifyGeometry,
    OriginalVerifyLayout, OriginalVerifyRow, OriginalVerifyWindow, Physical, QSA_ASSET, QSA_ASSET_SHA, QSA_ENTRIES,
    RESERVE, Rc, RefCell, Result, STATE_WORDS, StagedWindow, combine, diag, kernels, profile, resources,
};

mod verify_bank_and_canonical_gdn_open;
pub(super) use verify_bank_and_canonical_gdn_open::admission;
pub(super) use verify_bank_and_canonical_gdn_open::admit;
pub(super) use verify_bank_and_canonical_gdn_open::check_canonical_lengths;
pub(super) use verify_bank_and_canonical_gdn_open::check_commands;
pub(super) use verify_bank_and_canonical_gdn_open::command;
pub(crate) use verify_bank_and_canonical_gdn_open::gather_rows_module;
pub(super) use verify_bank_and_canonical_gdn_open::handle;
pub(super) use verify_bank_and_canonical_gdn_open::poison;
pub(super) use verify_bank_and_canonical_gdn_open::sealed_asset;
pub(super) use verify_bank_and_canonical_gdn_open::share_window_modules;
pub(super) use verify_bank_and_canonical_gdn_open::transport;
pub(super) use verify_bank_and_canonical_gdn_open::zero;
mod original_verify_bank;
mod physical;
mod verify_bank_plan_and_window_rows;
