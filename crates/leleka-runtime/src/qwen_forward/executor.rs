//! STRA-169 executor shell. Ordered composition and reset remain unimplemented.
#![allow(dead_code)]

use super::contract::{Error, Position, Result, Stage, TokenId};
use super::session::QwenSession;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(crate) struct QwenForward;

impl QwenForward {
    pub(crate) fn step(
        _binding: &ModelBinding,
        _token: TokenId,
        _pos: Position,
        _session: &mut QwenSession,
    ) -> Result<TokenId> {
        Err(Error::Unsupported(Stage::Executor))
    }

    pub(crate) fn reset(_session: &mut QwenSession) -> Result<()> {
        Err(Error::Unsupported(Stage::Session))
    }
}
