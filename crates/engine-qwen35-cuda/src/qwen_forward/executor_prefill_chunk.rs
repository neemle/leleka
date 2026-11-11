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

#[path = "executor_prefill_chunk/target_step_product.rs"]
mod target_step_product;
#[allow(unused_imports)]
use target_step_product::chunk_diagnostic;
#[path = "executor_prefill_chunk/qwen_forward.rs"]
mod qwen_forward;
pub(crate) use qwen_forward::PrefillChunkInputs;
use qwen_forward::PrefillChunkPlan;
#[path = "executor_prefill_chunk/prepare_micro_ffn_rows.rs"]
mod prepare_micro_ffn_rows;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use prepare_micro_ffn_rows::{MicroEnv, prepare_micro_ffn_rows};
#[path = "executor_prefill_chunk/prepare_q6_layer_columns.rs"]
mod prepare_q6_layer_columns;
#[allow(unused_imports)]
use prepare_q6_layer_columns::prepare_q6_layer_columns;
#[path = "executor_prefill_chunk/check_chunk_on_loaded.rs"]
mod check_chunk_on_loaded;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(in crate::qwen_forward) use check_chunk_on_loaded::check_chunk_on_loaded;
#[path = "executor_prefill_chunk/read_chunk_attention_ffn.rs"]
mod read_chunk_attention_ffn;
#[allow(unused_imports)]
use read_chunk_attention_ffn::{AttentionHandoff, read_chunk_attention_ffn};
