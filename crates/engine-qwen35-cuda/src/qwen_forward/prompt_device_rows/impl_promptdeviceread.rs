//! Moved out of the parent module by STRA-338: impl PromptDeviceRead, fn produce_original_gdn, fn
//! produce_original_qsa, impl PromptDeviceNormedRows, impl PromptDeviceRead.

#[allow(unused_imports)]
use super::*;

mod impl_promptdeviceread_2;
mod produce_original_gdn_fn;
pub(in crate::qwen_forward) use produce_original_gdn_fn::QsaLayerDevices;
#[allow(unused_imports)]
pub(super) use produce_original_gdn_fn::produce_original_gdn;
#[allow(unused_imports)]
pub(super) use produce_original_gdn_fn::produce_original_qsa;
