//! Groups the submodules `verify_bank_and_canonical_gdn_open`, `original_verify_bank`, `physical` and 1 more.
//! Split out of `original_verify` to keep its files under the line limit.

use super::{
    ASSET, ASSET_SHA, Arg, CANONICAL_BYTES, Canonical, Cell, Command, Context, DeviceBuffer, DeviceRef, ENTRIES, Error,
    HISTORY_WORDS, LAYER_BYTES, MappedAllocation, Module, OriginalGraphResources, OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyGdnJournal, OriginalVerifyGdnWeights, OriginalVerifyGeometry,
    OriginalVerifyLayout, OriginalVerifyRow, OriginalVerifyWindow, Physical, QSA_ASSET, QSA_ASSET_SHA, QSA_ENTRIES,
    RESERVE, Rc, RefCell, Result, STATE_WORDS, StagedWindow, combine, diag, kernels, profile, resources,
};

mod verify_bank_and_canonical_gdn_open;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::admission;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::admit;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::check_canonical_lengths;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::check_commands;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::command;
#[allow(unused_imports)]
pub(crate) use verify_bank_and_canonical_gdn_open::gather_rows_module;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::handle;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::poison;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::sealed_asset;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::share_window_modules;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::transport;
#[allow(unused_imports)]
pub(super) use verify_bank_and_canonical_gdn_open::zero;
mod original_verify_bank;
mod physical;
mod verify_bank_plan_and_window_rows;
