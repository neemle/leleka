//! OutputStage: the loaded Q6_K output head, split into loading and logits (`output_stage_load_and_logits`) and the
//! sampling and projection of a mixed residual (`output_stage_sampling_projection`).

use super::{
    ACTIVATION_BYTES, BindingIdentity, Context, DeviceBuffer, Dimension, EMBEDDING, Error, FiniteF32, FiniteLogits,
    GrStage, HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, InjectedResidual, LOGIT_BYTES, LayerId, LogitValues,
    LogitsRow, ModelBinding, OUTPUT_STAGE_BUDGET, OUTPUT_WEIGHT_BYTES, OutputStage, Position, Q6KProjectionShape,
    QwenStepTxn, ResidualAtLayer, Result, Stage, TokenId, VOCABULARY, binding_error, combine, decode_logits,
    driver_error, encode_activation, greedy, selected_token, validate_weight_owner,
};

mod output_stage_load_and_logits;
mod output_stage_sampling_projection;
