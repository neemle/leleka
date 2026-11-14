//! PromptDeviceRead: a read of the prompt chunk's device rows at one GR role, split into producing the Original GDN
//! and QSA layers (`produce_original_gdn`) and validating and completing the read (`read_completion`).

use super::{
    Context, DenseWeightCache, Dimension, Error, GrRole, InputReady, LayerId, ModelBinding, OriginalDeviceBlock,
    OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalPromptDevice, OriginalPromptPhase, OriginalPromptTxn,
    PromptDeviceNormedRows, PromptDeviceRead, PromptDeviceRows, PromptWeights, QwenStepTxn, Result, TokenLayer,
    micro_driver_error, run_transfer,
};

mod produce_original_gdn;
mod read_completion;
pub(in crate::qwen_forward) use produce_original_gdn::QsaLayerDevices;
pub(super) use produce_original_gdn::produce_original_gdn;
pub(super) use produce_original_gdn::produce_original_qsa;
