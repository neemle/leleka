//! Moved out of the parent module by STRA-338: impl OriginalPromptExecutor (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
