//! Binding adapter for the literal Original physical prefill arena.
//! Reuses the one real MMQ/native owners and immutable encoded shared weights;
//! routed experts come from the actual registered retained model bank.
//! This does not fabricate scalar FFN rows or publish a session checkpoint.
use super::{
    Context, DeviceBuffer, EncodedWeight, Entry, Error, HashMap, MmqRoutingPolicy, MmqWorkspace, ModelBinding,
    MoeExpertSelection, MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, Rc, Result,
    binding_error, driver_error, original_dual_layout,
};
use crate::qwen_forward::prefill_profile::{self as prof, Stage as PStage};
use crate::qwen_forward::{contract::LayerId, dense_weight_cache::DenseWeightCache};
use leleka_cuda_driver::{GdnNativeFormat, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
/// Test harness switch for in-process paired A/B (`LELEKA_PREFILL_STREAM_SEQ`): -1 = the environment, 0 off, 1 on.
pub static PREFILL_STREAM_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
static SPAN_CACHE_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

#[path = "cache_original_prompt/prompt_stream_settings.rs"]
mod prompt_stream_settings;
#[allow(unused_imports)]
use prompt_stream_settings::native_format;
#[allow(unused_imports)]
use prompt_stream_settings::prompt_stream_settings;
#[allow(unused_imports)]
pub(crate) use prompt_stream_settings::set_span_cache_override;
#[allow(unused_imports)]
pub(crate) use prompt_stream_settings::span_cache_enabled;
#[path = "cache_original_prompt/moe_weight_cache.rs"]
mod moe_weight_cache;
#[path = "cache_original_prompt/moe_weights_original_prompt.rs"]
mod moe_weights_original_prompt;
#[path = "cache_original_prompt/prompt_layer_fns.rs"]
mod prompt_layer_fns;
pub(in crate::qwen_forward) use prompt_layer_fns::PromptWeightOwners;
