//! Candidate concrete layer-major composer with actual batch FFN GR injection.
//! Selected port retains actual micro-window GR/QKV owners across causal
//! attention, then completes the whole FFN GR bank. Qualification is pending.
#![allow(dead_code)]
use super::super::session::chunk::QwenChunkTxn;
use super::*;
#[derive(Clone, Copy)]
enum ChunkMoePolicy {
    Native,
    ExperimentalResidentMmq,
    ExperimentalRetainedGr,
    ExperimentalNativeIntegerIq3RetainedGr,
    ExperimentalMtpVerification,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    Layer0Diagnostic,
}
#[path = "executor_mtp_window.rs"]
pub(in crate::qwen_forward) mod mtp_window;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_mmq_evaluation.rs"]
mod mmq_evaluation;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_window_numeric.rs"]
mod window_numeric;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_native_mmq_evaluation.rs"]
mod native_mmq_evaluation;

#[path = "executor_prefill_chunk/impl_targetstepproduct.rs"]
mod impl_targetstepproduct;
#[allow(unused_imports)]
use impl_targetstepproduct::chunk_diagnostic;
#[path = "executor_prefill_chunk/impl_qwenforward.rs"]
mod impl_qwenforward;
pub(crate) use impl_qwenforward::PrefillChunkInputs;
use impl_qwenforward::PrefillChunkPlan;
#[path = "executor_prefill_chunk/prepare_micro_ffn_rows_fn.rs"]
mod prepare_micro_ffn_rows_fn;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use prepare_micro_ffn_rows_fn::{MicroEnv, prepare_micro_ffn_rows};
#[path = "executor_prefill_chunk/prepare_q6_layer_columns_fn.rs"]
mod prepare_q6_layer_columns_fn;
#[allow(unused_imports)]
use prepare_q6_layer_columns_fn::prepare_q6_layer_columns;
#[path = "executor_prefill_chunk/check_chunk_on_loaded_fn.rs"]
mod check_chunk_on_loaded_fn;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(in crate::qwen_forward) use check_chunk_on_loaded_fn::check_chunk_on_loaded;
#[path = "executor_prefill_chunk/read_chunk_attention_ffn.rs"]
mod read_chunk_attention_ffn;
#[allow(unused_imports)]
use read_chunk_attention_ffn::{AttentionHandoff, read_chunk_attention_ffn};
