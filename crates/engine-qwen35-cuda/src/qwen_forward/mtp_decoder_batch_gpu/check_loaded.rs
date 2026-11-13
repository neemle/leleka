//! Defines `Shared`, `Refs`, `Chain` and 2 more.
//! Split out of `batch_gpu` to keep its files under the line limit.

use super::{
    AssertUnwindSafe, Collection, DenseWeightCache, Dimension, DraftHeadOwners, Driver, Error, Expected,
    InheritedKarArchive, KarPleCache, KnownNext, ModelBinding, MoeWeightCache, MtpDecoder, MtpInput, MtpSession,
    MtpWindowError, MtpWindowRequest, MtpWindowSpec, OutputStage, PathBuf, Position, PostcommitCancellation,
    PrefillStepProduct, Qwen4ExpArtifact, QwenForward, QwenSession, ROW_CAP, Rc, ReadyMtpChunk, RefCell, Report,
    ResetReplaySnapshot, Result, SNAPSHOT_CAP, Stage, StepSessions, TRANSACTION_CAP, TargetStepProduct, TokenId, VOCAB,
    VerificationChunk, VerificationSource, VerifiedGgufFile, WindowCaches, WindowOwners, collection, different_token,
    mtp, observe, row_matches,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::path;
use crate::qwen_forward::mtp_decode::MtpVerifiedWindow;

/// The window preparation of one flow against the candidate cache. The prepared window borrows the target session
/// alone, so the call is spelled out where the session and the report must stay separately borrowable.
macro_rules! prepare_window {
    ($flow:expr, $candidate:expr, ($source:expr, $proposals:expr, $eos:expr)) => {
        QwenForward::prepare_mtp_target_window(
            $crate::qwen_forward::executor::VerificationChunk {
                binding: $flow.shared.binding,
                source: $crate::qwen_forward::executor::VerificationSource { product: $source, eos: $eos },
                proposals: $proposals,
                output: $flow.shared.output,
                dense_cache: $flow.shared.dense,
                host_remaining: TRANSACTION_CAP,
            },
            &mut $flow.target,
            Some(&mut *$flow.shared.kar),
            $candidate,
            || false,
        )
    };
}

/// The loan of the loaded stages every scalar step, window preparation and decoder window runs against.
pub(super) struct Shared<'a, 'o, 'p, 'k, 'd> {
    pub(super) binding: &'a ModelBinding,
    pub(super) output: &'a OutputStage<'o, 'p>,
    pub(super) dense: &'a DenseWeightCache<'d>,
    pub(super) kar: &'a mut KarPleCache<'k>,
}

/// The tokens and draft snapshots every later phase compares against.
struct Refs {
    seed: TokenId,
    next: TokenId,
    wrong: TokenId,
    true_next: TokenId,
    expected_draft: mtp::MtpChunkNumericSnapshot,
    continued_draft: mtp::MtpChunkNumericSnapshot,
}
/// The scalar references; the single-use ones are consumed (and dropped) by the phase that last needs them.
struct Chain {
    refs: Refs,
    seed_expected: Expected,
    expected0: Expected,
    expected1: Expected,
    expected_tail: Expected,
    expected_continued: Expected,
}
/// The actual scalar seed, first and second rows and the draft warmed over them.
struct Prefix {
    source: TargetStepProduct,
    row0: TargetStepProduct,
    row1: TargetStepProduct,
    draft: MtpDecoder,
    seed_expected: Expected,
    expected0: Expected,
    expected1: Expected,
    expected_draft: mtp::MtpChunkNumericSnapshot,
    tokens: (TokenId, TokenId, TokenId, TokenId),
}
struct Flow<'a, 'ctx, 'o, 'p, 'k, 'd> {
    shared: Shared<'a, 'o, 'p, 'k, 'd>,
    context: &'ctx Rc<leleka_cuda_driver::Context<'ctx>>,
    cache_slot: &'a mut Option<MoeWeightCache<'ctx>>,
    target: QwenSession<'ctx>,
    report: Report,
    fresh: ResetReplaySnapshot,
    zero: TokenId,
}

#[path = "check_loaded/position_at.rs"]
mod position_at;
#[allow(unused_imports)]
use position_at::admit_binding;
#[allow(unused_imports)]
use position_at::position_at;
#[path = "check_loaded/flow.rs"]
mod flow;
#[path = "check_loaded/flow_decode_edge_scenarios.rs"]
mod flow_decode_edge_scenarios;
#[allow(unused_imports)]
pub(super) use flow_decode_edge_scenarios::check_loaded;
