//! Groups the submodules `qwen_chunk_txn_attention_sources`, `qwen_chunk_txn_begin`, `qwen_chunk_txn_ffn_after_atten...
//! Split out of `chunk` to keep its files under the line limit.

use super::{
    ActiveMicroWindow, AttentionProgress, AttentionSource, BatchProgress, ChunkAttentionRow, ChunkCommit,
    ChunkDraftPublication, ChunkFfnRow, ChunkMicroWindow, ChunkRowResidual, Context, Dimension, Error, FfnInjectionRow,
    GdnChunkAnchor, GdnChunkJournal, GdnChunkMicro, GdnChunkRow, GdnChunkSeal, GdnChunkStart, GdnPrior, GrRole,
    InjectedResidual, InputReady, LayerId, MicroProgress, ModelBinding, PlePrior, Position, PreparedLayerRow,
    PromptInit, QsaIndexPrior, QwenChunkTxn, QwenSession, QwenStepTxn, Rc, Result, Row, STATE_CAPACITY, Stage,
    TargetStepOrigin, TokenId, TokenLayer, host_charge, host_charge_bounded,
};

mod qwen_chunk_txn_attention_sources;
mod qwen_chunk_txn_begin;
mod qwen_chunk_txn_ffn_after_attention;
mod qwen_chunk_txn_finish_publish;
mod qwen_chunk_txn_gdn_micro;
mod qwen_chunk_txn_layer_batch;
mod qwen_chunk_txn_micro_inputs;
mod qwen_chunk_txn_micro_window;
mod qwen_chunk_txn_rows_and_witness;
