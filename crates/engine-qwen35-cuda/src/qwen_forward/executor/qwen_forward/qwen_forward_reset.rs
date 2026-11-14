//! Methods of `QwenForward`: `reset`.
//! Split out of `qwen_forward` to keep its files under the line limit.

use super::{QwenForward, QwenSession, Result};

impl QwenForward {
    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}
