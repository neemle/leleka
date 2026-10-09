//! STRA-168 output and greedy shells. No finite logits or token are fabricated.
#![allow(dead_code)]

use super::contract::{Error, Result, Stage, TokenId};
use super::input::ResidualStreams;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::ModelBinding;

pub(super) struct FiniteLogits {
    private: (),
}
pub(crate) struct OutputStage;

impl OutputStage {
    pub(super) fn logits(
        _binding: &ModelBinding,
        _residual: &ResidualStreams,
        _txn: &mut QwenStepTxn,
    ) -> Result<FiniteLogits> {
        Err(Error::Unsupported(Stage::Output))
    }
}

pub(super) fn greedy(_logits: FiniteLogits) -> Result<TokenId> {
    Err(Error::Unsupported(Stage::Greedy))
}
