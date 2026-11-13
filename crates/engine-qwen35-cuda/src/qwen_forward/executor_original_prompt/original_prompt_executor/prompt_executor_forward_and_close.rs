//! Groups the submodules `prompt_chunk_forward`, `prompt_executor_close`.
//! Split out of `original_prompt_executor` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "prompt_executor_forward_and_close/prompt_chunk_forward.rs"]
mod prompt_chunk_forward;
#[path = "prompt_executor_forward_and_close/prompt_executor_close.rs"]
mod prompt_executor_close;
