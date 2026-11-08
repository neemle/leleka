//! Retained, decomposed native GDN with immutable recurrent candidates.
//! Fixed CUDA slots remain unqualified until the independent interval gate.
#![allow(dead_code)]
use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, InputBindingError, ModelBinding,
};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape,
};
#[path = "gdn_state.rs"]
mod state;
use state::GdnStateKey;
pub(super) use state::{GdnOwner, GdnPending, GdnPrior};
#[path = "gdn_state_mirror.rs"]
mod mirror;
pub(super) use mirror::{ALL_MIRROR_BYTES, GdnStateMirror};
#[path = "gdn_input_scratch.rs"]
mod input_scratch;
pub(super) use input_scratch::{GdnInputLease, GdnInputScratch};
#[path = "gdn_chain.rs"]
mod chain;
pub(in crate::qwen_forward) use chain::QkScratch;
// Original default fused T1 step (STRA-169): runtime entry of the closed `GdnFusedT1` driver program.
#[path = "gdn_chunk_device.rs"]
pub(in crate::qwen_forward) mod chunk_device;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chunk_fused.rs"]
mod chunk_fused;
#[path = "gdn_chunk_producer.rs"]
pub(in crate::qwen_forward) mod chunk_producer;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_fused_t1_step.rs"]
mod fused_t1_step;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_prefill_batch.rs"]
pub(in crate::qwen_forward) mod prefill_batch;
#[path = "gdn_verification.rs"]
pub(in crate::qwen_forward) mod verification;
const WIDTH: usize = 128;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 48;
const CHANNELS: usize = 10240;
const VALUES: usize = 6144;
const HISTORY_ELEMENTS: usize = CHANNELS * 3;
const STATE_ELEMENTS: usize = WIDTH * VALUE_HEADS * WIDTH;
// Recurrence: two786432 state buffers + Q/K/V/gates/output = 6357376B.
// Independent projection tile peak < 1MiB; convolution < 0.5MiB.
const DEVICE_PEAK: usize = 128 * 1024 * 1024;
type CandidatePair = (Box<[f32]>, Box<[f32]>);
pub(in crate::qwen_forward) const FOUR_BORROW_BYTES: usize = (2 * CHANNELS + 48 + 48) * 4;
pub(super) struct GdnReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
    pending: Option<GdnPending>,
}
pub(crate) struct GdnStage;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_input_scratch_gpu.rs"]
mod input_scratch_gpu_tests;
static POOL_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
#[cfg(test)]
type CandidateFixture = (TokenLayer, Box<[f32]>, Box<[f32]>, Box<[f32]>);

#[cfg(test)]
mod tests {
    use super::super::contract::{Position, TokenId};
    use super::*;
    fn identity() -> TokenLayer {
        TokenLayer::new(
            TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap(),
            Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
            LayerId::new(0, Dimension::new(48).unwrap()).unwrap(),
        )
    }
    #[test]
    fn budget_and_typed_failures_refuse_before_weights() {
        assert_eq!(preflight_budget(DEVICE_PEAK, 0), Ok(()));
        assert_eq!(preflight_budget(DEVICE_PEAK, 1), Err(Error::InputAllocation));
        assert_eq!(preflight_budget(usize::MAX, usize::MAX), Err(Error::InputAllocation));
        assert_eq!(binding_error(InputBindingError::Read), Error::InputRead);
        assert_eq!(binding_error(InputBindingError::Allocation), Error::InputAllocation);
        assert_eq!(driver_error(DriverError::UnsupportedQwenOperation), Error::Unsupported(Stage::Gdn));
        assert_eq!(driver_error(DriverError::ContextPoisoned), Error::CudaExecution);
    }
    fn finite_specials() -> [f32; 12] {
        [
            0.0f32,
            -0.0,
            1.0,
            f32::MIN_POSITIVE / 2.0,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001),
        ]
    }
    fn assert_finite_scan_agrees(specials: &[f32; 12], len: usize) {
        let clean: Vec<f32> = (0..len).map(|i| specials[i % 6]).collect();
        assert_eq!(all_finite(&clean), clean.iter().all(|v| v.is_finite()));
        assert!(all_finite(&clean));
        for (at, bad) in [(0usize, 6usize), (len / 2, 8), (len.saturating_sub(1), 10), (len / 3, 11)] {
            if len == 0 {
                continue;
            }
            let mut values = clean.clone();
            values[at.min(len - 1)] = specials[bad];
            assert_eq!(all_finite(&values), values.iter().all(|v| v.is_finite()), "len {len} at {at}");
            assert!(!all_finite(&values));
        }
    }
    #[test]
    fn branch_free_finite_check_equals_is_finite() {
        let specials = finite_specials();
        for len in [0usize, 1, 3, 8191, 8192, 8193, 20000] {
            assert_finite_scan_agrees(&specials, len);
        }
        assert_eq!(validate_values(&[1.0, f32::NAN], 2), Err(Error::NonFinite));
        assert_eq!(validate_values(&[1.0], 2), Err(Error::InvalidDimension));
        assert_eq!(validate_values(&[1.0, 2.0], 2), Ok(()));
    }
    #[test]
    fn original_state_layout_and_modulo_mapping_distinguish_rivals() {
        // Literal source addresses from native_gdn.cu, independent of PTX.
        for (r, h, c, index) in [(0, 0, 0, 0), (0, 1, 0, 128), (1, 0, 0, 6144), (127, 47, 127, 786431)] {
            assert_eq!(state_index(r, h, c), Ok(index));
        }
        for (h, k) in [(0, 0), (15, 15), (16, 0), (31, 15), (32, 0), (47, 15)] {
            assert_eq!(key_head(h), Ok(k));
        }
        for (r, h, c) in [(128, 0, 0), (0, 48, 0), (0, 0, 128), (usize::MAX, 0, 0)] {
            assert_eq!(state_index(r, h, c), Err(Error::InvalidDimension));
        }
        assert_eq!(key_head(48), Err(Error::InvalidDimension));
    }
    fn assert_poisoned_candidate_refused(target: usize, prior: &[f32], prior_bits: &[u32]) {
        let mut state = vec![0.0; STATE_ELEMENTS];
        let mut history = vec![0.0; HISTORY_ELEMENTS];
        let mut output = vec![0.0; 2560];
        let values = match target {
            0 => &mut state,
            1 => &mut history,
            _ => &mut output,
        };
        *values.last_mut().unwrap() = f32::from_bits(0x7fc0_0000);
        assert!(matches!(
            validate_candidates(
                identity(),
                state.into_boxed_slice(),
                history.into_boxed_slice(),
                output.into_boxed_slice()
            ),
            Err(Error::NonFinite)
        ));
        assert_eq!(prior.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), prior_bits);
    }
    fn assert_short_history_refused(prior: &[f32]) {
        assert!(matches!(
            validate_candidates(
                identity(),
                prior.to_vec().into_boxed_slice(),
                vec![0.0; HISTORY_ELEMENTS - 1].into_boxed_slice(),
                vec![0.0; 2560].into_boxed_slice()
            ),
            Err(Error::InvalidDimension)
        ));
    }
    fn assert_clean_candidates_publish(prior: Vec<f32>) {
        let ready = validate_candidates(
            identity(),
            prior.into_boxed_slice(),
            vec![-0.0; HISTORY_ELEMENTS].into_boxed_slice(),
            vec![-0.0; 2560].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(ready.0, identity());
        assert!(ready.1.iter().chain(ready.2.iter()).chain(ready.3.iter()).all(|v| v.to_bits() == 0x80000000));
    }
    #[test]
    fn every_candidate_validates_before_ready_publication() {
        let prior = vec![-0.0_f32; STATE_ELEMENTS];
        let prior_bits: Vec<_> = prior.iter().map(|v| v.to_bits()).collect();
        for target in 0..3 {
            assert_poisoned_candidate_refused(target, &prior, &prior_bits);
        }
        assert_short_history_refused(&prior);
        assert_clean_candidates_publish(prior);
    }
    #[test]
    fn finite_input_overflow_must_not_hide_behind_sigmoid_zero() {
        // CPU failure-domain fact, not a CUDA or whole GDN qualification.
        let exponential = 100.0_f32.exp();
        assert!(exponential.is_infinite());
        assert_eq!(1.0 / (1.0 + exponential), 0.0);
        assert_eq!(validate_values(&[exponential], 1), Err(Error::NonFinite));
        assert_eq!(validate_values(&[f32::NEG_INFINITY], 1), Err(Error::NonFinite));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use chunk_device::numeric_gpu::run_gdn_chunk_numeric;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_four_borrow_gpu.rs"]
mod four_borrow_gpu;

// Physical Original prompt output retains the same affine arena lease.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_prompt_device.rs"]
mod prompt_device;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use prompt_device::{PromptLayer, PromptProgram, PromptSource};

mod impl_gdnready;
mod impl_gdnstage;
mod step_cached_fn;
#[allow(unused_imports)]
use step_cached_fn::preflight_budget;
#[allow(unused_imports)]
use step_cached_fn::project_chain_input;
#[allow(unused_imports)]
use step_cached_fn::step_cached;
mod project_fn;
#[allow(unused_imports)]
use project_fn::convolve;
#[allow(unused_imports)]
use project_fn::dispatch_projection;
#[allow(unused_imports)]
use project_fn::normalize_qk;
#[allow(unused_imports)]
use project_fn::project_retained;
#[allow(unused_imports)]
use project_fn::{ProjectionOperands, project};
mod gates_fn;
#[allow(unused_imports)]
use gates_fn::{GateHostOperands, OutNormScale};
mod step_operands;
#[allow(unused_imports)]
use gates_fn::all_finite;
#[allow(unused_imports)]
use gates_fn::allocate;
#[allow(unused_imports)]
use gates_fn::binding_error;
#[allow(unused_imports)]
use gates_fn::download;
#[allow(unused_imports)]
use gates_fn::download_unchecked;
#[allow(unused_imports)]
use gates_fn::gates;
#[allow(unused_imports)]
use gates_fn::out_norm;
#[allow(unused_imports)]
pub(super) use gates_fn::pool_enabled;
#[allow(unused_imports)]
use gates_fn::recur;
#[allow(unused_imports)]
use gates_fn::release;
#[allow(unused_imports)]
pub(crate) use gates_fn::set_pool_override;
#[allow(unused_imports)]
use gates_fn::upload;
#[allow(unused_imports)]
use gates_fn::validate_values;
#[allow(unused_imports)]
use gates_fn::zeros;
#[allow(unused_imports)]
use step_operands::MirrorStep;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use step_operands::{
    DeviceChunkRow, GdnLayerInput, GdnMatrixLayout, LeaseClaim, LeasedProjection, MirrorAuthority, ProjectedQkvSource,
    ReadoutClaim, RecurrenceOperands,
};
mod driver_error_fn;
#[allow(unused_imports)]
pub(super) use driver_error_fn::driver_error;
#[allow(unused_imports)]
use driver_error_fn::key_head;
#[allow(unused_imports)]
use driver_error_fn::state_index;
#[cfg(test)]
#[allow(unused_imports)]
use driver_error_fn::validate_candidates;
