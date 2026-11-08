//! Binding adapter for the literal Original physical prefill arena.
//! Reuses the one real MMQ/native owners and immutable encoded shared weights;
//! routed experts come from the actual registered retained model bank.
//! This does not fabricate scalar FFN rows or publish a session checkpoint.
use super::*;
use crate::qwen_forward::prefill_profile::{self as prof, Stage as PStage};
use crate::qwen_forward::{contract::LayerId, dense_weight_cache::DenseWeightCache};
use leleka_cuda_driver::{GdnNativeFormat, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
/// Test harness switch for in-process paired A/B (`LELEKA_PREFILL_STREAM_SEQ`): -1 = the environment, 0 off, 1 on.
pub static PREFILL_STREAM_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
static SPAN_CACHE_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

#[path = "cache_original_prompt/prompt_stream_settings_fn.rs"]
mod prompt_stream_settings_fn;
#[allow(unused_imports)]
use prompt_stream_settings_fn::native_format;
#[allow(unused_imports)]
use prompt_stream_settings_fn::prompt_stream_settings;
#[allow(unused_imports)]
pub(crate) use prompt_stream_settings_fn::set_span_cache_override;
#[allow(unused_imports)]
pub(crate) use prompt_stream_settings_fn::span_cache_enabled;
#[path = "cache_original_prompt/impl_moeweightcache.rs"]
mod impl_moeweightcache;
#[path = "cache_original_prompt/impl_moeweightcache_2.rs"]
mod impl_moeweightcache_2;
#[path = "cache_original_prompt/prompt_layer_fns.rs"]
mod prompt_layer_fns;
pub(in crate::qwen_forward) use prompt_layer_fns::PromptWeightOwners;
