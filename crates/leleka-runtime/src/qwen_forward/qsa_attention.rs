//! STRA-165 attention shell. Prepared products are consumed, never fabricated.
#![allow(dead_code)]

use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::qsa_index::QsaPrepared;
use super::session::{QsaAttentionPrior, QwenStepTxn};
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct QsaReady {
    identity: TokenLayer,
}
pub(crate) struct QsaAttentionStage;

impl QsaAttentionStage {
    pub(super) fn decode(
        _binding: &ModelBinding,
        layer: LayerId,
        prepared: QsaPrepared,
        _prior: &QsaAttentionPrior,
        txn: &mut QwenStepTxn,
    ) -> Result<QsaReady> {
        prepared.validate_for(txn.token(), txn.position(), layer)?;
        Err(Error::Unsupported(Stage::QsaAttention))
    }
}
