//! Groups the submodules `qwen_chunk_txn_begin_verification`, `qwen_chunk_txn_verification_state`, `qwen_chunk_txn_v...
//! Split out of `verify` to keep its files under the line limit.

use super::{
    ChunkCommit, ChunkRowResidual, Dimension, Error, GdnChunkAnchor, GdnChunkJournal, GdnPrior, GrRole, HOST_LIMIT,
    InjectedResidual, LayerId, ModelBinding, Position, PrefixState, QwenChunkTxn, QwenSession, QwenStepTxn, Rc, Result,
    Row, STATE_CAPACITY, Stage, TargetStepProduct, TokenId, TokenLayer, VerificationJournal, VerifiedDraftPublication,
    VerifiedTargetPrefix, greedy_prefix, host_charge_bounded, verification_extra_charge,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::ResetReplaySnapshot;

#[path = "qwen_chunk_txn/qwen_chunk_txn_begin_verification.rs"]
mod qwen_chunk_txn_begin_verification;
#[path = "qwen_chunk_txn/qwen_chunk_txn_verification_state.rs"]
mod qwen_chunk_txn_verification_state;
#[path = "qwen_chunk_txn/qwen_chunk_txn_verified_prefix.rs"]
mod qwen_chunk_txn_verified_prefix;
