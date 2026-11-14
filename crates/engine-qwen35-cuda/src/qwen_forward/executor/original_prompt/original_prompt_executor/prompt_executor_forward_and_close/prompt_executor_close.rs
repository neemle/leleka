//! Consuming `close` of the executor; the retirement of the owners itself is `close_inner`.

use super::{OriginalPromptExecutor, Result};

impl<'ctx> OriginalPromptExecutor<'ctx> {
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
