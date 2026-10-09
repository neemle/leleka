//! STRA-163 GDN shell. No recurrent state is read or updated.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::gr::ResidualReady;
use super::session::{GdnPrior, QwenStepTxn};
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct GdnReady {
    identity: TokenLayer,
}
pub(crate) struct GdnStage;

impl GdnStage {
    pub(super) fn step(
        _binding: &ModelBinding,
        _layer: LayerId,
        _input: &ResidualReady,
        _prior: &GdnPrior,
        _txn: &mut QwenStepTxn,
    ) -> Result<GdnReady> {
        Err(Error::Unsupported(Stage::Gdn))
    }
}
