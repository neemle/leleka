//! STRA-166 router shell and its producer-owned opaque product.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Position, Result, Stage, TokenId, TokenLayer};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct RouterLogits {
    private: (),
}
pub(super) struct RoutedExperts {
    identity: TokenLayer,
}

impl RoutedExperts {
    // Private to this producing module. No shell creates routed output.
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

pub(crate) struct MoeRouteStage;

impl MoeRouteStage {
    pub(super) fn route(
        _binding: &ModelBinding,
        _layer: LayerId,
        _logits: &RouterLogits,
        _token: TokenId,
        _txn: &mut QwenStepTxn,
    ) -> Result<RoutedExperts> {
        Err(Error::Unsupported(Stage::MoeRoute))
    }
}
