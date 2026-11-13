//! Groups the submodules `joint_chunk`, `prefill_chunk_cached_windowed`, `prefill_chunk_native_windowed` and 1 more.
//! Split out of `prefill_chunk` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "qwen_forward/joint_chunk.rs"]
mod joint_chunk;
#[allow(unused_imports)]
use joint_chunk::AllocationTrace;
pub(crate) use joint_chunk::PrefillChunkInputs;
pub(super) use joint_chunk::PrefillChunkPlan;
#[path = "qwen_forward/prefill_chunk_cached_windowed.rs"]
mod prefill_chunk_cached_windowed;
#[path = "qwen_forward/prefill_chunk_native_windowed.rs"]
mod prefill_chunk_native_windowed;
#[path = "qwen_forward/prefill_chunk_planned.rs"]
mod prefill_chunk_planned;
