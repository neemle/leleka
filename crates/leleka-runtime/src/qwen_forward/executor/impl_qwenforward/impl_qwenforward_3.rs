//! Moved out of the parent module by STRA-338: impl QwenForward (3).

#[allow(unused_imports)]
use super::*;



impl QwenForward {

    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}
