//! Groups the submodules `output_stage_load_and_logits`, `output_stage_sampling_projection`.
//! Split out of `output` to keep its files under the line limit.

use super::{
    ACTIVATION_BYTES, BindingIdentity, Context, DeviceBuffer, Dimension, EMBEDDING, Error, FiniteF32, FiniteLogits,
    GrStage, HEAD_GREEDY_WORKSPACE_BYTES, HeadGreedySelection, InjectedResidual, LOGIT_BYTES, LayerId, LogitValues,
    LogitsRow, ModelBinding, OUTPUT_STAGE_BUDGET, OUTPUT_WEIGHT_BYTES, OutputStage, Position, Q6KProjectionShape,
    QwenStepTxn, ResidualAtLayer, Result, Stage, TokenId, VOCABULARY, binding_error, combine, decode_logits,
    driver_error, encode_activation, greedy, selected_token, validate_weight_owner,
};

mod output_stage_load_and_logits;
mod output_stage_sampling_projection;
