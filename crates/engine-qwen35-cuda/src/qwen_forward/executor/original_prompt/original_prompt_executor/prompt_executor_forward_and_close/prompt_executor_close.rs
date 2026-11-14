//! Methods of `OriginalPromptExecutor`: `close`.
//! Split out of `prompt_executor_forward_and_close` to keep its files under the line limit.

use super::{OriginalPromptExecutor, Result};

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
