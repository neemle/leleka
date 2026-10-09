//! STRA-161 input shell. No embedding or PLE data is produced.
#![allow(dead_code)]

use super::contract::{Error, Position, Result, Stage, TokenId};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct InputReady {
    token: TokenId,
    position: Position,
    streams: ResidualStreams,
}

pub(super) struct ResidualStreams {
    private: (),
}

impl InputReady {
    pub(super) fn token(&self) -> TokenId {
        self.token
    }
    pub(super) fn position(&self) -> Position {
        self.position
    }
    pub(super) fn streams(&self) -> &ResidualStreams {
        &self.streams
    }
}

pub(crate) struct InputStage;

impl InputStage {
    pub(super) fn consume(
        _binding: &ModelBinding,
        _token: TokenId,
        _pos: Position,
        _txn: &mut QwenStepTxn,
    ) -> Result<InputReady> {
        Err(Error::Unsupported(Stage::Input))
    }
}
