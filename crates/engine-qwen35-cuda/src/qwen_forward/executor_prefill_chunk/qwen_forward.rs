//! Moved out of the parent module by STRA-338: impl QwenForward.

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
