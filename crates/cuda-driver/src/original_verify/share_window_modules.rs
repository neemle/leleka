//! Parent of the verify bank files: opening the bank and canonical GDN, the bank staging, its physical resources and
//! the plan and window row accessors, with the imports they share.

use super::{
    ASSET, ASSET_SHA, Arg, CANONICAL_BYTES, Canonical, Cell, Command, Context, DeviceBuffer, DeviceRef, ENTRIES, Error,
    HISTORY_WORDS, LAYER_BYTES, MappedAllocation, Module, OriginalGraphResources, OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyGdnJournal, OriginalVerifyGdnWeights, OriginalVerifyGeometry,
    OriginalVerifyLayout, OriginalVerifyRow, OriginalVerifyWindow, Physical, QSA_ASSET, QSA_ASSET_SHA, QSA_ENTRIES,
    RESERVE, Rc, RefCell, Result, STATE_WORDS, StagedWindow, combine, diag, kernels, profile, resources,
};

mod verify_bank_canonical_gdn;
pub(super) use verify_bank_canonical_gdn::admission;
pub(super) use verify_bank_canonical_gdn::admit;
pub(super) use verify_bank_canonical_gdn::check_canonical_lengths;
pub(super) use verify_bank_canonical_gdn::check_commands;
pub(super) use verify_bank_canonical_gdn::command;
pub(crate) use verify_bank_canonical_gdn::gather_rows_module;
pub(super) use verify_bank_canonical_gdn::handle;
pub(super) use verify_bank_canonical_gdn::poison;
pub(super) use verify_bank_canonical_gdn::sealed_asset;
pub(super) use verify_bank_canonical_gdn::share_window_modules;
pub(super) use verify_bank_canonical_gdn::transport;
pub(super) use verify_bank_canonical_gdn::zero;
mod original_verify_bank;
mod physical;
mod verify_bank_plan_access;
