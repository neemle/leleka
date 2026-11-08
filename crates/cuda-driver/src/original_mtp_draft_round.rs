//! The inputs of one MTP draft round (STRA-338): the ring it writes into, the verifier window it continues from, how
//! its tokens are chosen and where the public array form puts them. The actor, the drafter and the engine adapters
//! pass these instead of a long positional argument list.

use crate::{
    MtpInt8Snapshot, MtpOriginalInt8, NativeHeadSelection, OriginalMtpFullPolicy, OriginalVerifyWindow, SamplerParams,
};

/// The draft ring a round writes into, the snapshot of its prior state and the full-forward policy of the round.
pub struct DraftTarget<'a, 'ctx> {
    pub ring: &'a mut MtpOriginalInt8<'ctx>,
    pub prior: &'a MtpInt8Snapshot,
    pub policy: &'a OriginalMtpFullPolicy,
}

/// A completed verifier window with the head selection of the same transaction and the last accepted row of the
/// window: what a regular round continues from.
pub struct AcceptedWindow<'ctx> {
    pub window: OriginalVerifyWindow<'ctx>,
    pub selection: NativeHeadSelection,
    pub accepted_row: usize,
}

/// The single-row verifier window of the final prompt seed and the number of rows `T` the first round repeats it
/// for (the Original repeat-row path).
pub struct RepeatRowWindow<'ctx> {
    pub window: OriginalVerifyWindow<'ctx>,
    pub selection: NativeHeadSelection,
    pub rows: usize,
}

/// How a round chooses its tokens: the probability floor, the draft cap and the coupled sampling request of the
/// actor's settings.
pub struct DraftSampling<'a> {
    pub min_probability: f32,
    pub max_drafts: i32,
    pub coupled: Option<(SamplerParams, &'a [i32; 4096])>,
}

/// The caller's output arrays of the public array form: the draft tokens and, when wanted, their probabilities.
pub struct DraftOutput<'a> {
    pub drafts: &'a mut [i32],
    pub probabilities: Option<&'a mut [f32]>,
}
