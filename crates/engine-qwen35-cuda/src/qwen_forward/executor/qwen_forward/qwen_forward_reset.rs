//! `QwenForward::reset`: returns the session to the empty prompt.

use super::{QwenForward, QwenSession, Result};

impl QwenForward {
    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}
