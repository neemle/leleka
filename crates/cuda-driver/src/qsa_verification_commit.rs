//! Literal Verifier QSA commit over the ACTUAL twelve resident index images.
//! Owns those images; it never constructs an earlier checkpoint from final data.
//! Child of qsa_resident_index. All graph aggregates retain this same Rc journal.
use super::{
    Cell, Context, Coverage, DeviceBuffer, DeviceRef, Error, NativeBatchWorkspace, OriginalQsaIndexCheckpoint,
    OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaResidentIndex, Rc, Result,
};
use crate::OriginalCapture;
use crate::original_verify::abi::{Arg, Command};
use crate::original_verify::{OriginalVerifyBank, OriginalVerifyGdnJournal};
use crate::owner_loan::OwnerLoan;
use std::cell::RefCell;
/// Resolved Original analytic constants, and actual optional retained device
/// tables. Process policy is fixed before capture by the genuine model adapter.
#[derive(Clone)]
pub struct OriginalVerifyRope<'ctx> {
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub corr_low: f32,
    pub corr_high: f32,
    pub ext_factor: f32,
    pub magnitude: f32,
    pub positions: Option<DeviceRef<'ctx>>,
    pub angles: Option<(DeviceRef<'ctx>, DeviceRef<'ctx>, usize)>,
}
/// Addresses of one QSA layer's fixed owners (see `OriginalVerifyQsaJournal::window_addresses`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OriginalVerifyQsaWindowAddresses {
    pub resident: [u64; 4],
    pub table: u64,
    pub host: [u64; 4],
    pub resolver: [u64; 7],
    pub slots: usize,
    pub pooled: u64,
    pub pooled_bytes: usize,
    pub dead: u64,
    pub dead_bytes: usize,
}
struct Live {
    generation: u64,
    position: usize,
    rows: usize,
    armed: bool,
}
/// Actual source gamma references, table owners and index images stay alive
/// through ALL graph captures/replays and accepted-prefix commits.
/// The verifier retains both Original QSA state owners.  The index image alone
/// is insufficient: upstream `verify.cpp` appends the real K/V projections
/// before the indexer and resolves attention from that same K/V prefix.
pub struct OriginalVerifyQsaJournal<'ctx> {
    context: &'ctx Context<'ctx>,
    /// The owners; `None` while they are out on loan (`lend` / `take_back`).
    indices: [RefCell<Option<OriginalQsaResidentIndex<'ctx>>>; 12],
    mapped: [RefCell<Option<OriginalQsaMappedJournal<'ctx>>>; 12],
    loan: RefCell<OwnerLoan<[verify_qsa_journal_loan::OwnerPrint; 12]>>,
    gamma: [DeviceRef<'ctx>; 12],
    rope: OriginalVerifyRope<'ctx>,
    live: RefCell<Live>,
    failed: Cell<bool>,
    /// `set_window_snapshots`: the index state (12 x `WINDOW_STATE_BYTES`) and the PLE history image at the start of
    /// every window, for `discard_window`.
    snapshots: Cell<bool>,
    snapshot: RefCell<Vec<u8>>,
    ple_snapshot: RefCell<Vec<u8>>,
}

#[path = "qsa_verification_commit/original_verify_rope.rs"]
mod original_verify_rope;
#[allow(unused_imports)]
use original_verify_rope::overlaps;
#[allow(unused_imports)]
use original_verify_rope::whole;
#[path = "qsa_verification_commit/original_verify_qsa_journal.rs"]
mod original_verify_qsa_journal;
#[path = "qsa_verification_commit/verify_qsa_journal_loan.rs"]
mod verify_qsa_journal_loan;
pub use verify_qsa_journal_loan::OriginalQsaOwners;
#[path = "qsa_verification_commit/verify_qsa_journal_capture_commit.rs"]
mod verify_qsa_journal_capture_commit;
#[path = "qsa_verification_commit/verify_qsa_journal_index_image.rs"]
mod verify_qsa_journal_index_image;
#[path = "qsa_verification_commit/verify_qsa_journal_publish_discard.rs"]
mod verify_qsa_journal_publish_discard;
#[path = "qsa_verification_commit/verify_qsa_journal_rearm.rs"]
mod verify_qsa_journal_rearm;
