//! Private complete-state journal for a bounded target verification window.
//! No provisional row is a committed TargetStepProduct or an origin.
use super::{
    ChunkCommit, ChunkRowResidual, Error, GdnChunkAnchor, GdnChunkJournal, GdnPrior, GrRole, InjectedResidual, LayerId,
    ModelBinding, PlePrior, Position, QsaIndexPrior, QwenChunkTxn, QwenSession, QwenStepTxn, Rc, Result, Row,
    STATE_CAPACITY, Stage, TargetStepOrigin, TokenId, TokenLayer, attention_pointer_bytes, host_charge_bounded,
    rolling_state_bytes,
};
#[cfg(test)]
use super::{Dimension, GdnChunkStart, PromptInit};
use crate::qwen_forward::executor::TargetStepProduct;

const HOST_LIMIT: usize = 512 * 1024 * 1024;
pub(super) struct PrefixState {
    ple: Option<PlePrior>,
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    device_gdn: [Option<Rc<crate::qwen_forward::gdn::verification::VerifiedRow>>; STATE_CAPACITY],
    qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
    head: Option<TokenId>,
}
pub(super) struct VerificationJournal {
    states: Vec<PrefixState>,
    device_lease: Option<Rc<crate::qwen_forward::gdn::verification::ActiveLease>>,
}

/// Constructor is confined to complete genuine target results and their
/// current source greedy token. A count alone never grants publication.
pub(in crate::qwen_forward) struct VerifiedTargetPrefix {
    chunk: Rc<()>,
    origin: TargetStepOrigin,
    count: usize,
    next: TokenId,
}

pub(in crate::qwen_forward) trait VerifiedDraftPublication {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>, prefix: &VerifiedTargetPrefix) -> Result<()>;
    fn publish(self);
}

#[cfg(test)]
mod tests;

mod verified_target_prefix;
use verified_target_prefix::greedy_prefix;
use verified_target_prefix::verification_extra_charge;
mod qwen_chunk_txn;
