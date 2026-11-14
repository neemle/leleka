//! Parent of QsaWindow, the launch planner of one QSA layer in the verifier window; its submodules split the prelude
//! rows, the query/key paths and the select-and-attend steps while sharing these imports.

use super::{
    A, ATTENTION, ATTN_CHUNK, ArenaMap, Bf16GemvExtents, CLUSTER, CLUSTER_ENTRIES, CLUSTER_MAX_QUERIES, DECODE_POSTOPS,
    EPS, Error, GATE, KV_APPEND, Launch, LaunchExtent, OriginalVerifyGeometry, OriginalVerifyQsaKvBinding,
    OriginalVerifyQsaPolicy, PAGE_SIZE, QsaLayerAddrs, QsaRope, QsaWindow, RESOLVER, Result, RopeAbi, RopeRows, Rows,
    SCORE_MAX_QUERIES, SCORE_SINGLE, SELECT, SPLIT, Span, StridedRows, declared_i32, grid_u32, max_blocks,
    plan_bf16_gemv, rope_abi, scratch_floats,
};

mod qsa_window_prelude_rows;
mod qsa_window_query_key_paths;
mod qsa_window_attention_launches;
