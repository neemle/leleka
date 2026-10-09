//! STRA-167 expert shell. No expert result or partial combination is published.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::gr::ResidualReady;
use super::moe_route::RoutedExperts;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct ExpertReady {
    identity: TokenLayer,
}
pub(crate) struct MoeExpertStage;

impl MoeExpertStage {
    pub(super) fn execute(
        _binding: &ModelBinding,
        layer: LayerId,
        route: RoutedExperts,
        _input: &ResidualReady,
        txn: &mut QwenStepTxn,
    ) -> Result<ExpertReady> {
        route.validate_for(txn.token(), txn.position(), layer)?;
        Err(Error::Unsupported(Stage::MoeExpert))
    }
}
