//! Selected qsa_attend baseline over the exact candidate FP16 cache.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::qsa_index::{
    QsaAttendBuffers, QsaPrepared, QsaSelectedCache, admit_budget, allocate, download, driver_error, project,
    project_cached_out, release, upload, upload_bytes, validate_values,
};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding, QsaMatrixRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
const Q: usize = 6144;
pub(super) struct QsaReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
}
pub(crate) struct QsaAttentionStage;
// Only the actual gate helper below can construct this paired device/host
// capability. No caller supplies a substitute host slice for a GPU buffer.
pub(super) struct QsaGated<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
struct QsaAttended<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Box<[f32]>,
    failed: Rc<Cell<bool>>,
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_query_heads_use_contiguous_groups_of_twelve() {
        let groups: Vec<usize> = (0..24).map(|h| h / 12).collect();
        assert_eq!(&groups[..12], &[0; 12]);
        assert_eq!(&groups[12..], &[1; 12]);
        // One-cell reference with different KV heads exposes modulo grouping.
        let v = [3.0_f64, -7.0];
        for (h, &group) in groups.iter().enumerate() {
            assert_eq!(v[group], if h < 12 { 3.0 } else { -7.0 });
        }
    }
    #[test]
    fn same_cache_double_reference_is_stable_at_extreme_finite_scores() {
        let scores = [1000.0_f64, 999.0, -1000.0];
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps = scores.map(|x| (x - max).exp());
        let denominator: f64 = exps.iter().sum();
        let weights = exps.map(|x| x / denominator);
        let values = [2.0_f64, 6.0, 100.0];
        let result: f64 = weights.iter().zip(values).map(|(a, v)| a * v).sum();
        assert!(weights.iter().all(|x| x.is_finite()));
        assert_eq!(weights[2], 0.0);
        assert!((result - 3.0757656854799804).abs() < 1e-14);
    }
    #[test]
    fn malformed_attention_input_refuses_before_any_provider_call() {
        assert_eq!(validate_values(&[f32::NAN], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[f32::INFINITY], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[], Q), Err(Error::InvalidDimension));
        assert_eq!(super::super::qsa_index::validate_ids(&[], 1), Err(Error::InvalidDimension));
        assert_eq!(super::super::qsa_index::validate_ids(&[1, 0], 2), Err(Error::InvalidPosition));
        assert_eq!(super::super::qsa_index::validate_ids(&[0, 0], 2), Err(Error::InvalidPosition));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_attention_reuse_gpu.rs"]
mod retained_gpu_tests;

// Separately selected factory/decoder; original None/default bodies stay exact.
#[path = "qsa_attention_scratch.rs"]
pub(in crate::qwen_forward) mod attention_scratch;

// Native prompt products originate only in the whole completed index/KV/MMA
// producer below. The causal session callback consumes each true completed prefix.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct NativeAttended<'source, 'ctx> {
    identity: TokenLayer,
    binding: BindingIdentity,
    provider: Rc<crate::model_binding::qwen4exp_input::QsaWeights>,
    source: &'source super::gr::ResidualReady,
    context: &'ctx Context<'ctx>,
    origin: super::session::TargetStepOrigin,
    values: Box<[f32]>,
    gate: Box<[f32]>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct NativePromptAttentionBatch<'source, 'lease, 'ctx> {
    index: super::qsa_prompt_index::PromptIndexBatch<'source, 'lease, 'ctx>,
    append: leleka_cuda_driver::CompletedQsaKvAppend,
    values: Box<[f32]>,
    binding: BindingIdentity,
    layer: LayerId,
    context: &'ctx Context<'ctx>,
    origin: super::session::TargetStepOrigin,
    provider: Rc<crate::model_binding::qwen4exp_input::QsaWeights>,
}

mod impl_qsaready;
#[allow(unused_imports)]
use impl_qsaready::decode_cached;
mod decode_selected_cached_fn;
#[allow(unused_imports)]
use decode_selected_cached_fn::SelectedKvBytes;
#[allow(unused_imports)]
use decode_selected_cached_fn::attend_retained;
#[allow(unused_imports)]
use decode_selected_cached_fn::attention_driver_error;
#[allow(unused_imports)]
use decode_selected_cached_fn::decode_selected_cached;
#[allow(unused_imports)]
use decode_selected_cached_fn::gate_retained;
#[allow(unused_imports)]
use decode_selected_cached_fn::release_retained;
#[allow(unused_imports)]
use decode_selected_cached_fn::upload_retained_bytes;
#[allow(unused_imports)]
use decode_selected_cached_fn::upload_retained_f32;
mod impl_nativeattended;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use impl_nativeattended::PromptDevices;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use impl_nativeattended::{ChunkLayer, ProvenRow};
