//! Retained, decomposed native GDN with immutable recurrent candidates.
//! Fixed CUDA slots remain unqualified until the independent interval gate.
#![allow(dead_code)]
use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::session::QwenStepTxn;
use crate::model_binding::weight_binding::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, InputBindingError, ModelBinding,
};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape,
};
mod state;
use state::GdnStateKey;
pub(super) use state::{GdnOwner, GdnPending, GdnPrior};
mod mirror;
pub(super) use mirror::GdnStateMirror;
mod input_scratch;
pub(super) use input_scratch::{GdnInputLease, GdnInputScratch};
mod chain;
pub(in crate::qwen_forward) use chain::QkScratch;
// Original default fused T1 step (STRA-169): runtime entry of the closed `GdnFusedT1` driver program.
pub(in crate::qwen_forward) mod chunk_device;
/// The candidate recurrent state and convolution history, in the order the driver fetches them.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) type StateHistory = (Box<[f32]>, Box<[f32]>);
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod chunk_fused;
pub(in crate::qwen_forward) mod chunk_producer;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod fused_t1_step;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) mod prefill_batch;
pub(in crate::qwen_forward) mod verification;
/// The widths of one GDN layer of a model: the sizes of its recurrent state, convolution history and per-token
/// vectors, all taken from the model's `Dims`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) struct GdnShape {
    /// Hidden width: the mixed activation a layer reads.
    pub(in crate::qwen_forward) mixed: usize,
    /// Convolution channels: queries, keys and values.
    pub(in crate::qwen_forward) channels: usize,
    /// Width of the value state, and of the layer's output.
    pub(in crate::qwen_forward) values: usize,
    /// Width of the query (and of the key) vector.
    pub(in crate::qwen_forward) qk: usize,
    /// Value heads: the width of the gate and of the beta vectors.
    pub(in crate::qwen_forward) heads: usize,
    /// Elements of the convolution history (three steps of every channel).
    pub(in crate::qwen_forward) history: usize,
    /// Elements of the recurrent state.
    pub(in crate::qwen_forward) state: usize,
    /// The head width of the recurrence (the state size of one head).
    pub(in crate::qwen_forward) head: usize,
    /// Layers of the model, and the spacing of its sparse-attention layers.
    pub(in crate::qwen_forward) layers: usize,
    pub(in crate::qwen_forward) interval: usize,
}
impl GdnShape {
    /// The Flash-Next widths, which the tests pin.
    pub(in crate::qwen_forward) const FLASH_NEXT: Self = Self::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
    pub(in crate::qwen_forward) const fn of(dims: leleka_cuda_driver::Dims) -> Self {
        let channels = dims.conv_channels();
        Self {
            mixed: dims.n,
            channels,
            values: dims.value_width(),
            qk: dims.key_heads * dims.state_size,
            heads: dims.value_heads,
            history: channels * 3,
            state: dims.state_size * dims.value_heads * dims.state_size,
            head: dims.state_size,
            layers: dims.layers,
            interval: dims.full_interval,
        }
    }
    /// Bytes of the recurrent state.
    pub(in crate::qwen_forward) const fn state_bytes(self) -> usize {
        self.state * 4
    }
    /// Bytes the four-borrow scratch of a layer charges.
    pub(in crate::qwen_forward) const fn four_borrow_bytes(self) -> usize {
        (2 * self.channels + 2 * self.heads) * 4
    }
}
/// The GDN widths of the model a context was created for.
pub(in crate::qwen_forward) fn shape_of(context: &Context<'_>) -> GdnShape {
    GdnShape::of(context.dims())
}
// Independent projection tile peak < 1MiB; convolution < 0.5MiB.
const DEVICE_PEAK: usize = 128 * 1024 * 1024;
type CandidatePair = (Box<[f32]>, Box<[f32]>);
pub(super) struct GdnReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
    pending: Option<GdnPending>,
}
pub(crate) struct GdnStage;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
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
            Position::new(0, crate::qwen_forward::contract::trained_dimension()).unwrap(),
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
        let mut state = vec![0.0; 786_432];
        let mut history = vec![0.0; 30_720];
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
                vec![0.0; 30_720 - 1].into_boxed_slice(),
                vec![0.0; 2560].into_boxed_slice()
            ),
            Err(Error::InvalidDimension)
        ));
    }
    fn assert_clean_candidates_publish(prior: Vec<f32>) {
        let ready = validate_candidates(
            identity(),
            prior.into_boxed_slice(),
            vec![-0.0; 30_720].into_boxed_slice(),
            vec![-0.0; 2560].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(ready.0, identity());
        assert!(ready.1.iter().chain(ready.2.iter()).chain(ready.3.iter()).all(|v| v.to_bits() == 0x80000000));
    }
    #[test]
    fn the_flash_next_shape_is_the_old_fixed_widths() {
        let shape = GdnShape::FLASH_NEXT;
        assert_eq!((shape.mixed, shape.channels, shape.values, shape.qk), (2560, 10_240, 6144, 2048));
        assert_eq!((shape.heads, shape.head, shape.history, shape.state), (48, 128, 30_720, 786_432));
        assert_eq!((shape.layers, shape.interval), (48, 4));
        assert_eq!(shape.state_bytes(), 3_145_728);
        assert_eq!(shape.four_borrow_bytes(), 82_304);
        assert_eq!(chunk_device::chunk_device_charge(shape), 6_291_460);
        assert_eq!(verification::device_bytes(shape), 18_350_596);
    }
    #[test]
    fn the_qwen4_shape_follows_its_widths() {
        let shape = GdnShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        assert_eq!((shape.mixed, shape.channels, shape.values, shape.qk), (2048, 8192, 4096, 2048));
        assert_eq!((shape.heads, shape.head, shape.history, shape.state), (32, 128, 24_576, 524_288));
        assert_eq!((shape.layers, shape.interval), (40, 4));
        assert_eq!(chunk_device::chunk_device_charge(shape), 4_194_308);
    }
    #[test]
    fn every_candidate_validates_before_ready_publication() {
        let prior = vec![-0.0_f32; 786_432];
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
mod four_borrow_gpu;

// Physical Original prompt output retains the same affine arena lease.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod prompt_device;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) use prompt_device::{PromptLayer, PromptProgram, PromptSource};

mod cached_step;
mod gdn_ready;
mod stage_steps;
use cached_step::preflight_budget;
use cached_step::project_chain_input;
use cached_step::step_cached;
mod projection;
use projection::convolve;
use projection::dispatch_projection;
use projection::normalize_qk;
#[cfg(test)]
use projection::project_retained;
use projection::{ProjectionOperands, project};
mod gates;
use gates::{GateHostOperands, OutNormScale};
mod step_operands;
#[cfg(test)]
use gates::all_finite;
use gates::allocate;
use gates::binding_error;
use gates::download;
use gates::download_unchecked;
use gates::gates;
use gates::out_norm;
pub(super) use gates::pool_enabled;
use gates::recur;
use gates::release;
#[cfg(test)]
pub(crate) use gates::set_pool_override;
use gates::upload;
use gates::validate_values;
use gates::zeros;
use step_operands::MirrorStep;
pub(in crate::qwen_forward) use step_operands::{
    DeviceChunkRow, GdnLayerInput, GdnMatrixLayout, LeaseClaim, LeasedProjection, MirrorAuthority, ProjectedQkvSource,
    ReadoutClaim, RecurrenceOperands,
};
mod driver_error;
pub(super) use driver_error::driver_error;
#[cfg(test)]
use driver_error::key_head;
#[cfg(test)]
#[cfg(test)]
use driver_error::state_index;
#[cfg(test)]
use driver_error::validate_candidates;
