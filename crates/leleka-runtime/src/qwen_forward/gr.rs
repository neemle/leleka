//! STRA-162 gated-residual shell. No residual math is implemented.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::input::ResidualStreams;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct ResidualReady {
    identity: TokenLayer,
}

impl ResidualReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
}

pub(crate) struct GrStage;

impl GrStage {
    pub(super) fn apply(
        _binding: &ModelBinding,
        _layer: LayerId,
        _streams: &ResidualStreams,
        _txn: &mut QwenStepTxn,
    ) -> Result<ResidualReady> {
        Err(Error::Unsupported(Stage::Gr))
    }
}
