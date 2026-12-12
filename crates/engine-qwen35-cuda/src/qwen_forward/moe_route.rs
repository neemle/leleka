//! STRA-166 fixed CUDA router and its producer-owned opaque products.
#![allow(dead_code)]

use super::contract::{Dimension, Error, ExpertId, FiniteF32, LayerId, Position, Result, Stage, TokenId, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::session::QwenStepTxn;
use crate::model_binding::weight_binding::{BindingIdentity, GrRole, InputBindingError, ModelBinding, MoeRouteWeights};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, Error as DriverError};

const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const LOGITS_BYTES: usize = EXPERTS * std::mem::size_of::<f32>();
const IDS_BYTES: usize = SELECTED * std::mem::size_of::<i32>();
const WEIGHTS_BYTES: usize = SELECTED * std::mem::size_of::<f32>();
const COLUMNS: usize = 2560;
const TILE_ROWS: usize = 64;
const PROJECTION_BYTES: usize = TILE_ROWS * COLUMNS * 2 + COLUMNS * 4 + TILE_ROWS * 4;

/// This router (the generic `router_top10_kernel` and the prefill micro-window's `route_kernel<16>`, both sealed PTX
/// with no Qwen4-35B image) selects 10 of 512 experts. A model that routes another count has no kernel here:
/// `Unsupported(MoeRoute)`. The Original serve path routes through the prompt device and the decode window, whose
/// kernels the Qwen4-35B set carries (`is_compiled_selection`), and never reaches this router.
pub(in crate::qwen_forward) fn admit_fixed_router(experts: u32, used: u32) -> Result<()> {
    match (experts as usize, used as usize) {
        (EXPERTS, SELECTED) => Ok(()),
        _ => Err(Error::Unsupported(Stage::MoeRoute)),
    }
}

/// Router logits admitted from the immediately preceding producer for one
/// artifact-bound token/layer. The fixed array is finite before it can exist.
pub(super) struct RouterLogits {
    binding: BindingIdentity,
    identity: TokenLayer,
    values: [f32; EXPERTS],
}

/// A complete route only. No caller can construct a partial ID/weight vector.
pub(super) struct RoutedExperts {
    binding: BindingIdentity,
    identity: TokenLayer,
    experts: [ExpertId; SELECTED],
    weights: [FiniteF32; SELECTED],
}

pub(crate) struct MoeRouteStage;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod projection_tests {
    use super::*;
    #[test]
    fn the_fixed_router_serves_flash_next_alone_and_refuses_another_count_by_kernel() {
        assert_eq!(admit_fixed_router(512, 10), Ok(()));
        for (experts, used) in [(256, 8), (256, 10), (512, 8), (0, 0)] {
            assert_eq!(admit_fixed_router(experts, used), Err(Error::Unsupported(Stage::MoeRoute)));
        }
    }
    #[test]
    fn projection_budget_counts_live_charge_before_weights_or_cuda() {
        assert_eq!(admit_projection_budget(1024, 1024 + 338176), Ok(()));
        assert_eq!(admit_projection_budget(1024, 1024 + 338175), Err(Error::InputAllocation));
        assert_eq!(admit_projection_budget(usize::MAX, usize::MAX), Err(Error::Overflow));
    }
    #[test]
    fn projection_tiles_preserve_all_row_positions_without_host_math() {
        let mut firsts = Vec::new();
        let rows = collect_logits(|first| {
            firsts.push(first);
            Ok(std::array::from_fn(|i| (first + i) as f32))
        })
        .unwrap();
        assert_eq!(firsts, [0, 64, 128, 192, 256, 320, 384, 448]);
        for (i, row) in rows.into_iter().enumerate() {
            assert_eq!(row, i as f32);
        }
        assert_eq!(PROJECTION_BYTES, 338176);
    }
    #[test]
    fn projection_late_tile_failure_returns_no_array_and_stops() {
        for error in [Error::InputRead, Error::InputAllocation, Error::CudaExecution] {
            let mut calls = 0;
            let result = collect_logits(|first| {
                calls += 1;
                if first == 384 { Err(error) } else { Ok([1.0; TILE_ROWS]) }
            });
            assert_eq!(result, Err(error));
            assert_eq!(calls, 7);
        }
    }
    #[test]
    fn projection_nonfinite_last_tile_cannot_publish_prior_rows() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let result = collect_logits(|first| {
                let mut rows = [0.0; TILE_ROWS];
                if first == 448 {
                    rows[63] = bad;
                }
                Ok(rows)
            });
            assert_eq!(result, Err(Error::NonFinite));
        }
        assert_eq!(validate_activation(&[0.0; COLUMNS - 1]), Err(Error::InvalidDimension));
        let mut values = [0.0; COLUMNS];
        values[2559] = f32::NAN;
        assert_eq!(validate_activation(&values), Err(Error::NonFinite));
    }
}

mod router_logits;
#[cfg(test)]
use router_logits::admit_projection_budget;
pub(super) use router_logits::validate_activation;
mod project_logits;
use project_logits::RouterInput;
use project_logits::binding_error;
#[cfg(test)]
use project_logits::collect_logits;
use project_logits::project_logits;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) use project_logits::route_batch_row;
use project_logits::route_with;
pub(super) use project_logits::validate_logits;
use project_logits::validate_request;
mod run_cuda;
pub(super) use run_cuda::map_driver_error;
use run_cuda::run_cuda;
