//! STRA-164 indexer shell and its producer-owned opaque product.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Position, Result, Stage, TokenId, TokenLayer};
use super::gr::ResidualReady;
use super::session::{QsaIndexPrior, QwenStepTxn};
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct QsaPrepared {
    identity: TokenLayer,
}

impl QsaPrepared {
    // Private to this producing module. No shell calls this to fake success.
    fn new(token: TokenId, position: Position, layer: LayerId) -> Self {
        Self {
            identity: TokenLayer::new(token, position, layer),
        }
    }

    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn validate_for(
        &self,
        token: TokenId,
        position: Position,
        layer: LayerId,
    ) -> Result<()> {
        self.identity.validate(token, position, layer)
    }
}

pub(crate) struct QsaIndexStage;

impl QsaIndexStage {
    pub(super) fn prepare(
        _binding: &ModelBinding,
        _layer: LayerId,
        _input: &ResidualReady,
        _pos: Position,
        _prior: &QsaIndexPrior,
        _txn: &mut QwenStepTxn,
    ) -> Result<QsaPrepared> {
        Err(Error::Unsupported(Stage::QsaIndex))
    }
}
