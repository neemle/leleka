//! STRA-166 fixed CUDA router and its producer-owned opaque products.
#![allow(dead_code)]

use super::contract::{
    Dimension, Error, ExpertId, FiniteF32, LayerId, Position, Result, Stage, TokenId, TokenLayer,
};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, MoeRouteWeights,
};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, Error as DriverError};

const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const LOGITS_BYTES: usize = EXPERTS * std::mem::size_of::<f32>();
const IDS_BYTES: usize = SELECTED * std::mem::size_of::<i32>();
const WEIGHTS_BYTES: usize = SELECTED * std::mem::size_of::<f32>();
const COLUMNS: usize = 2560;
const TILE_ROWS: usize = 64;
const PROJECTION_BYTES: usize = TILE_ROWS * COLUMNS * 2 + COLUMNS * 4 + TILE_ROWS * 4;

/// Router logits admitted from the immediately preceding producer for one
/// artifact-bound token/layer. The fixed array is finite before it can exist.
pub(super) struct RouterLogits {
    binding: BindingIdentity,
    identity: TokenLayer,
    values: [f32; EXPERTS],
}
impl RouterLogits {
    /// Called only by the preceding router-logit producer after it has computed
    /// this exact token/layer for the same verified model binding.
    fn from_preceding(
        binding: &ModelBinding,
        token: TokenId,
        position: Position,
        layer: LayerId,
        values: [f32; EXPERTS],
    ) -> Result<Self> {
        validate_logits(&values)?;
        Ok(Self {
            binding: binding.identity(),
            identity: TokenLayer::new(token, position, layer),
            values,
        })
    }

    #[cfg(test)]
    fn fixture(
        binding: BindingIdentity,
        token: TokenId,
        position: Position,
        layer: LayerId,
        values: [f32; EXPERTS],
    ) -> Result<Self> {
        validate_logits(&values)?;
        Ok(Self {
            binding,
            identity: TokenLayer::new(token, position, layer),
            values,
        })
    }
}

/// A complete route only. No caller can construct a partial ID/weight vector.
pub(super) struct RoutedExperts {
    binding: BindingIdentity,
    identity: TokenLayer,
    experts: [ExpertId; SELECTED],
    weights: [FiniteF32; SELECTED],
}
impl RoutedExperts {
    fn new(
        binding: BindingIdentity,
        identity: TokenLayer,
        experts: [ExpertId; SELECTED],
        weights: [FiniteF32; SELECTED],
    ) -> Self {
        Self {
            binding,
            identity,
            experts,
            weights,
        }
    }

    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }

    pub(super) fn experts(&self) -> &[ExpertId; SELECTED] {
        &self.experts
    }

    pub(super) fn weights(&self) -> &[FiniteF32; SELECTED] {
        &self.weights
    }

    pub(super) fn validate_for(
        &self,
        token: TokenId,
        position: Position,
        layer: LayerId,
    ) -> Result<()> {
        self.identity.validate(token, position, layer)
    }

    pub(super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        if self.binding.matches(binding) {
            Ok(())
        } else {
            Err(Error::IdentityMismatch)
        }
    }
}

pub(crate) struct MoeRouteStage;

impl MoeRouteStage {
    /// Native-profile router projection from the exact typed FFN GR read.
    pub(super) fn route_from_ffn(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &ResidualReady,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<RoutedExperts> {
        txn.validate_binding(&binding.identity())?;
        if layer.get() >= binding.layer_count() {
            return Err(Error::InvalidLayer);
        }
        if binding.expert_count() != EXPERTS as u32
            || binding.expert_used_count() != SELECTED as u32
        {
            return Err(Error::InvalidDimension);
        }
        residual.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
        let identity = residual.identity();
        identity.validate(txn.token(), txn.position(), layer)?;
        txn.validate_input(identity.token(), identity.position())?;
        validate_activation(residual.mixed())?;
        let context = txn.cuda_context()?;
        admit_projection_budget(context.allocated_bytes(), context.budget_bytes())?;
        let weights = binding
            .moe_route_weights(layer.get())
            .map_err(binding_error)?;
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        if let Some(cache) = cache
            && let Some(mut lease) = cache.router_scratch(binding, context, residual)?
        {
            let values = lease.project()?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if super::oracle_capture::enabled() {
                super::oracle_capture::stage_current("router_logits", &values)?;
            }
            let logits = RouterLogits::from_preceding(
                binding,
                identity.token(),
                identity.position(),
                layer,
                values,
            )?;
            let current = validate_request(binding, layer, &logits, identity.token(), txn)?;
            let routed = route_with(
                binding.identity(),
                binding.expert_count(),
                &logits,
                current,
                |values| lease.route(values),
            )?;
            lease.complete()?;
            return Ok(routed);
        }
        let values = project_logits(
            context,
            binding,
            &weights,
            residual.mixed(),
            layer.get(),
            cache,
        )?;

        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if super::oracle_capture::enabled() {
            super::oracle_capture::stage_current("router_logits", &values)?;
        }
        let logits = RouterLogits::from_preceding(
            binding,
            identity.token(),
            identity.position(),
            layer,
            values,
        )?;
        Self::route(binding, layer, &logits, identity.token(), txn)
    }

    /// Route one token using the closed, fixed CUDA Driver operation. The
    /// transaction owns the device context; no kernel name or geometry is
    /// supplied here. All products remain local until output validation ends.
    pub(super) fn route(
        binding: &ModelBinding,
        layer: LayerId,
        logits: &RouterLogits,
        token: TokenId,
        txn: &mut QwenStepTxn,
    ) -> Result<RoutedExperts> {
        let identity = validate_request(binding, layer, logits, token, txn)?;
        let context = txn.cuda_context()?;
        route_with(
            binding.identity(),
            binding.expert_count(),
            logits,
            identity,
            |values| run_cuda(context, values),
        )
    }
}

pub(super) fn validate_activation(values: &[f32]) -> Result<()> {
    if values.len() != COLUMNS {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

fn admit_projection_budget(allocated: usize, budget: usize) -> Result<()> {
    let charge = allocated
        .checked_add(PROJECTION_BYTES)
        .ok_or(Error::Overflow)?;
    if charge > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}

fn project_logits(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeRouteWeights,
    activation: &[f32],
    layer: u32,
    cache: Option<&DenseWeightCache<'_>>,
) -> Result<[f32; EXPERTS]> {
    let mut input_bytes = [0u8; COLUMNS * 4];
    for (bytes, value) in input_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(activation)
    {
        *bytes = value.to_bits().to_le_bytes();
    }
    let mut input = context
        .allocate(input_bytes.len())
        .map_err(map_driver_error)?;
    input.copy_from(&input_bytes).map_err(map_driver_error)?;
    let mut owned = None;
    let matrix = if let Some(cache) = cache {
        cache.router(binding, layer)?
    } else {
        let block = binding
            .moe_route_matrix_block(weights, 0, EXPERTS)
            .map_err(binding_error)?;
        let mut b = context
            .allocate(block.bytes().len())
            .map_err(map_driver_error)?;
        b.copy_from(block.bytes()).map_err(map_driver_error)?;
        owned = Some(b);
        owned.as_ref().ok_or(Error::IdentityMismatch)?
    };
    let mut output = context.allocate(EXPERTS * 4).map_err(map_driver_error)?;
    context
        .bf16_f32(
            matrix,
            &input,
            &mut output,
            Bf16ProjectionShape {
                rows: EXPERTS,
                columns: COLUMNS,
            },
        )
        .map_err(map_driver_error)?;
    let mut bytes = [0u8; EXPERTS * 4];
    output.copy_to(&mut bytes).map_err(map_driver_error)?;
    output.release().map_err(map_driver_error)?;
    if let Some(v) = owned {
        v.release().map_err(map_driver_error)?;
    }
    input.release().map_err(map_driver_error)?;
    let values = std::array::from_fn(|i| {
        f32::from_le_bytes(
            bytes[i * 4..i * 4 + 4]
                .try_into()
                .expect("fixed router output"),
        )
    });
    validate_logits(&values)?;
    Ok(values)
}

fn collect_logits(
    mut tile: impl FnMut(usize) -> Result<[f32; TILE_ROWS]>,
) -> Result<[f32; EXPERTS]> {
    let mut values = [0.0; EXPERTS];
    for first in (0..EXPERTS).step_by(TILE_ROWS) {
        let rows = tile(first)?;
        if rows.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        values[first..first + TILE_ROWS].copy_from_slice(&rows);
    }
    Ok(values)
}

fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
        _ => Error::InvalidDimension,
    }
}

fn validate_request(
    binding: &ModelBinding,
    layer: LayerId,
    logits: &RouterLogits,
    token: TokenId,
    txn: &QwenStepTxn,
) -> Result<TokenLayer> {
    let expert_count = binding.expert_count();
    let used_count = binding.expert_used_count();
    if expert_count != EXPERTS as u32 || used_count != SELECTED as u32 {
        return Err(Error::InvalidDimension);
    }

    let layer_bound = Dimension::new(u64::from(binding.layer_count()))?;
    if LayerId::new(u64::from(layer.get()), layer_bound)? != layer {
        return Err(Error::InvalidLayer);
    }

    let position = txn.position();
    if txn.token() != token {
        return Err(Error::IdentityMismatch);
    }
    txn.validate_binding(&binding.identity())?;
    txn.validate_binding(&logits.binding)?;
    logits.identity.validate(token, position, layer)?;
    validate_logits(&logits.values)?;
    txn.validate_input(token, position)?;
    Ok(TokenLayer::new(token, position, layer))
}

pub(super) fn validate_logits(values: &[f32; EXPERTS]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

fn route_with(
    binding: BindingIdentity,
    expert_count: u32,
    logits: &RouterLogits,
    identity: TokenLayer,
    execute: impl FnOnce(&[f32; EXPERTS]) -> Result<([i32; SELECTED], [f32; SELECTED])>,
) -> Result<RoutedExperts> {
    if expert_count != EXPERTS as u32 {
        return Err(Error::InvalidDimension);
    }
    if !binding.matches(&logits.binding) {
        return Err(Error::IdentityMismatch);
    }
    if identity != logits.identity {
        return Err(Error::IdentityMismatch);
    }
    validate_logits(&logits.values)?;
    let (raw_ids, raw_weights) = execute(&logits.values)?;
    routed_from_raw(binding, expert_count, identity, raw_ids, raw_weights)
}

/// The tail of `route_with`, shared with the Original batch router: raw CUDA ids / weights become the
/// producer-owned `RoutedExperts` only through these checks.
fn routed_from_raw(
    binding: BindingIdentity,
    expert_count: u32,
    identity: TokenLayer,
    raw_ids: [i32; SELECTED],
    raw_weights: [f32; SELECTED],
) -> Result<RoutedExperts> {
    let expert_bound = Dimension::new(u64::from(expert_count))?;
    let mut ids = [ExpertId::new(0, expert_bound)?; SELECTED];
    let mut seen = [false; EXPERTS];
    let mut weights = [FiniteF32::new(0.0)?; SELECTED];
    for index in 0..SELECTED {
        let id = ExpertId::from_signed(i64::from(raw_ids[index]), expert_bound)?;
        let slot = usize::try_from(id.get()).map_err(|_| Error::InvalidExpert)?;
        if seen[slot] {
            return Err(Error::InvalidExpert);
        }
        seen[slot] = true;

        let weight = FiniteF32::new(raw_weights[index])?;
        if !(0.0..=1.0).contains(&weight.get()) {
            return Err(Error::InvalidDimension);
        }
        // Normalized rank weights are non-increasing. Distinct source
        // probabilities may round to equal weights, so equality stays valid.
        if index > 0 && weight.get() > weights[index - 1].get() {
            return Err(Error::InvalidDimension);
        }
        ids[index] = id;
        weights[index] = weight;
    }
    Ok(RoutedExperts::new(binding, identity, ids, weights))
}


/// One row of the Original whole-window router (`MoePrefillStage::route_shared_micro`): the genuine FFN read's
/// identity and its raw top-10, checked by exactly the checks of a per-row CUDA route.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn route_batch_row(
    binding: &ModelBinding,
    expected: TokenLayer,
    row: &super::moe_prefill_batch::RouteRow,
) -> Result<RoutedExperts> {
    if row.identity != expected {
        return Err(Error::IdentityMismatch);
    }
    // The row's retained origin must be the incoming binding's own FFN read of this layer.
    row.validate_origin(&binding.identity(), expected.layer())?;
    if binding.expert_count() != EXPERTS as u32 {
        return Err(Error::InvalidDimension);
    }
    routed_from_raw(
        binding.identity(),
        binding.expert_count(),
        row.identity,
        row.ids,
        row.weights,
    )
}

fn run_cuda(
    context: &Context<'_>,
    values: &[f32; EXPERTS],
) -> Result<([i32; SELECTED], [f32; SELECTED])> {
    let mut logits_bytes = [0_u8; LOGITS_BYTES];
    for (chunk, value) in logits_bytes
        .as_chunks_mut::<{ std::mem::size_of::<f32>() }>()
        .0
        .iter_mut()
        .zip(values)
    {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }

    let mut input = context.allocate(LOGITS_BYTES).map_err(map_driver_error)?;
    let mut ids_buffer = context.allocate(IDS_BYTES).map_err(map_driver_error)?;
    let mut weights_buffer = context.allocate(WEIGHTS_BYTES).map_err(map_driver_error)?;

    input.copy_from(&logits_bytes).map_err(map_driver_error)?;
    context
        .qwen_route_top10(&input, &mut ids_buffer, &mut weights_buffer)
        .map_err(map_driver_error)?;

    let mut ids_bytes = [0_u8; IDS_BYTES];
    let mut weights_bytes = [0_u8; WEIGHTS_BYTES];
    ids_buffer
        .copy_to(&mut ids_bytes)
        .map_err(map_driver_error)?;
    weights_buffer
        .copy_to(&mut weights_bytes)
        .map_err(map_driver_error)?;

    // Explicit releases are part of success: a cleanup/restoration failure
    // withholds the host result. On an earlier error, Drop remains best-effort
    // and the poisoned Driver retains uncertain resources as its contract says.
    weights_buffer.release().map_err(map_driver_error)?;
    ids_buffer.release().map_err(map_driver_error)?;
    input.release().map_err(map_driver_error)?;

    let ids = std::array::from_fn(|index| {
        let start = index * std::mem::size_of::<i32>();
        i32::from_ne_bytes(
            ids_bytes[start..start + 4]
                .try_into()
                .expect("fixed ID extent"),
        )
    });
    let weights = std::array::from_fn(|index| {
        let start = index * std::mem::size_of::<f32>();
        f32::from_ne_bytes(
            weights_bytes[start..start + 4]
                .try_into()
                .expect("fixed weight extent"),
        )
    });
    Ok((ids, weights))
}

pub(super) fn map_driver_error(error: DriverError) -> Error {
    match error {
        DriverError::UnsupportedQwenOperation => Error::Unsupported(Stage::MoeRoute),
        DriverError::HostAllocation | DriverError::BudgetExceeded => Error::InputAllocation,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod projection_tests {
    use super::*;
    #[test]
    fn projection_budget_counts_live_charge_before_weights_or_cuda() {
        assert_eq!(admit_projection_budget(1024, 1024 + 338176), Ok(()));
        assert_eq!(
            admit_projection_budget(1024, 1024 + 338175),
            Err(Error::InputAllocation)
        );
        assert_eq!(
            admit_projection_budget(usize::MAX, usize::MAX),
            Err(Error::Overflow)
        );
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
        for error in [
            Error::InputRead,
            Error::InputAllocation,
            Error::CudaExecution,
        ] {
            let mut calls = 0;
            let result = collect_logits(|first| {
                calls += 1;
                if first == 384 {
                    Err(error)
                } else {
                    Ok([1.0; TILE_ROWS])
                }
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
        assert_eq!(
            validate_activation(&[0.0; COLUMNS - 1]),
            Err(Error::InvalidDimension)
        );
        let mut values = [0.0; COLUMNS];
        values[2559] = f32::NAN;
        assert_eq!(validate_activation(&values), Err(Error::NonFinite));
    }
}
