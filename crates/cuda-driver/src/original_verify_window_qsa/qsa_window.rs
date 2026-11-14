//! Groups the submodules `qsa_window_prelude_rows`, `qsa_window_query_key_paths`, `qsa_window_select_and_attend`.
//! Split out of `qsa` to keep its files under the line limit.

use super::{
    A, ATTENTION, ATTN_CHUNK, ArenaMap, Bf16GemvExtents, CLUSTER, CLUSTER_ENTRIES, CLUSTER_MAX_QUERIES, DECODE_POSTOPS,
    EPS, Error, GATE, KV_APPEND, Launch, LaunchExtent, OriginalVerifyGeometry, OriginalVerifyQsaKvBinding,
    OriginalVerifyQsaPolicy, PAGE_SIZE, QsaLayerAddrs, QsaRope, QsaWindow, RESOLVER, Result, RopeAbi, RopeRows, Rows,
    SCORE_MAX_QUERIES, SCORE_SINGLE, SELECT, SPLIT, Span, StridedRows, declared_i32, grid_u32, max_blocks,
    plan_bf16_gemv, rope_abi, scratch_floats,
};

#[path = "qsa_window/qsa_window_prelude_rows.rs"]
mod qsa_window_prelude_rows;
#[path = "qsa_window/qsa_window_query_key_paths.rs"]
mod qsa_window_query_key_paths;
#[path = "qsa_window/qsa_window_select_and_attend.rs"]
mod qsa_window_select_and_attend;
