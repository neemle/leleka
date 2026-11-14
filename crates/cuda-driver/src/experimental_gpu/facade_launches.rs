//! The launch methods of the `Experimental` facade, one module per program family.

use super::{
    ATTN_CHUNK_M2, ATTN_CHUNK_M3, ATTN_CHUNK_M4, ATTN_MERGE, AttendDestination, AttendKv, AttnPools, BatchRows,
    COPY_U4, CTL_INTS, CVEC_APPLY, Call, CellSelection, Context, ControlVector, CvecDims, DeviceBuffer, Error,
    Experimental, FWHT256, GatherIndex, KEYLESS_ROUTE, KvPair, KvShape, Launch, OptIn, PageStep, Paged, Program,
    Q4_APPEND_BATCH, Q4_APPEND_STEP, Q4_GATHER_STEP, Q8_APPEND_STEP, Q8_GATHER_STEP, Q8Pool, Q8PoolAppend, QueryBatch,
    RING_TABLE, ResolveDims, ResolveGeometry, ResolveIndex, Result, STEP_BYTES, STREAM_COPY, STREAM_RESET,
    STREAM_RESOLVE, StreamArrays, StreamDims, StreamMap, attn, experimental, i32_of, i64_of, invalid, stream_runs,
};

mod attention_launch;
mod program_and_kv_pool_launches;
mod stream_keyless_cvec_launches;
