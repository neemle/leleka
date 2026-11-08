//! Moved out of the parent module by STRA-338: impl QwenForward.

#[allow(unused_imports)]
use super::*;

#[path = "impl_qwenforward/joint_chunk.rs"]
mod joint_chunk;
#[allow(unused_imports)]
use joint_chunk::AllocationTrace;
pub(crate) use joint_chunk::PrefillChunkInputs;
pub(super) use joint_chunk::PrefillChunkPlan;
#[path = "impl_qwenforward/impl_qwenforward_2.rs"]
mod impl_qwenforward_2;
#[path = "impl_qwenforward/impl_qwenforward_2_2.rs"]
mod impl_qwenforward_2_2;
#[path = "impl_qwenforward/impl_qwenforward_3.rs"]
mod impl_qwenforward_3;
