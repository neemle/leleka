//! Groups the submodules `produce_original_gdn`, `read_completion`.
//! Split out of `prompt_device_rows` to keep its files under the line limit.

use super::{
    Context, DenseWeightCache, Dimension, Error, GrRole, InputReady, LayerId, ModelBinding, OriginalDeviceBlock,
    OriginalDeviceGrRead, OriginalDeviceNormedResidual, OriginalPromptDevice, OriginalPromptPhase, OriginalPromptTxn,
    PromptDeviceNormedRows, PromptDeviceRead, PromptDeviceRows, PromptWeights, QwenStepTxn, Result, TokenLayer,
    micro_driver_error, run_transfer,
};

mod produce_original_gdn;
mod read_completion;
pub(in crate::qwen_forward) use produce_original_gdn::QsaLayerDevices;
#[allow(unused_imports)]
pub(super) use produce_original_gdn::produce_original_gdn;
#[allow(unused_imports)]
pub(super) use produce_original_gdn::produce_original_qsa;
