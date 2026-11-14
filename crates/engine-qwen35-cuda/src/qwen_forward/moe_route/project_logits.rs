//! Router projection and route validation: the 512 router logits of one mixed residual, then the raw top-10 turned
//! into `RoutedExperts` only through the same checks, for a per-row and for a batch route. Validates request shape,
//! binding and finite logits; the router matrix is uploaded here only on the uncached diagnostic path, and every
//! owner is released explicitly.

use super::{
    Bf16ProjectionShape, BindingIdentity, COLUMNS, Context, DenseWeightCache, Dimension, EXPERTS, Error, ExpertId,
    FiniteF32, InputBindingError, LayerId, ModelBinding, MoeRouteWeights, QwenStepTxn, Result, RoutedExperts,
    RouterLogits, SELECTED, Stage, TILE_ROWS, TokenId, TokenLayer, map_driver_error,
};
use leleka_cuda_driver::DeviceBuffer;

fn activation_bytes(activation: &[f32]) -> [u8; COLUMNS * 4] {
    let mut input_bytes = [0u8; COLUMNS * 4];
    for (bytes, value) in input_bytes.as_chunks_mut::<4>().0.iter_mut().zip(activation) {
        *bytes = value.to_bits().to_le_bytes();
    }
    input_bytes
}

/// The uncached diagnostic uploads the router matrix once for this projection.
fn upload_router_matrix<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeRouteWeights,
) -> Result<DeviceBuffer<'ctx>> {
    let block = binding.moe_route_matrix_block(weights, 0, EXPERTS).map_err(binding_error)?;
    let mut b = context.allocate(block.bytes().len()).map_err(map_driver_error)?;
    b.copy_from(block.bytes()).map_err(map_driver_error)?;
    Ok(b)
}

/// Reads the projected logits back, releases every owner explicitly and checks the values finite.
fn finish_logits(
    output: DeviceBuffer<'_>,
    owned: Option<DeviceBuffer<'_>>,
    input: DeviceBuffer<'_>,
) -> Result<[f32; EXPERTS]> {
    let mut bytes = [0u8; EXPERTS * 4];
    output.copy_to(&mut bytes).map_err(map_driver_error)?;
    output.release().map_err(map_driver_error)?;
    if let Some(v) = owned {
        v.release().map_err(map_driver_error)?;
    }
    input.release().map_err(map_driver_error)?;
    let values =
        std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("fixed router output")));
    validate_logits(&values)?;
    Ok(values)
}

/// The mixed residual of one layer that the router projects, with the layer whose router matrix applies to it.
#[derive(Clone, Copy)]
pub(super) struct RouterInput<'a> {
    pub(super) layer: u32,
    pub(super) activation: &'a [f32],
}

pub(super) fn project_logits(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeRouteWeights,
    input: RouterInput<'_>,
    cache: Option<&DenseWeightCache<'_>>,
) -> Result<[f32; EXPERTS]> {
    let RouterInput { layer, activation } = input;
    let input_bytes = activation_bytes(activation);
    let mut input = context.allocate(input_bytes.len()).map_err(map_driver_error)?;
    input.copy_from(&input_bytes).map_err(map_driver_error)?;
    let mut owned = None;
    let matrix = if let Some(cache) = cache {
        cache.router(binding, layer)?
    } else {
        owned = Some(upload_router_matrix(context, binding, weights)?);
        owned.as_ref().ok_or(Error::IdentityMismatch)?
    };
    let mut output = context.allocate(EXPERTS * 4).map_err(map_driver_error)?;
    context
        .bf16_f32(matrix, &input, &mut output, Bf16ProjectionShape { rows: EXPERTS, columns: COLUMNS })
        .map_err(map_driver_error)?;
    finish_logits(output, owned, input)
}
pub(super) fn collect_logits(mut tile: impl FnMut(usize) -> Result<[f32; TILE_ROWS]>) -> Result<[f32; EXPERTS]> {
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

pub(super) fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
        _ => Error::InvalidDimension,
    }
}

fn check_request_shape(binding: &ModelBinding, layer: LayerId) -> Result<()> {
    let expert_count = binding.expert_count();
    let used_count = binding.expert_used_count();
    if expert_count != EXPERTS as u32 || used_count != SELECTED as u32 {
        return Err(Error::InvalidDimension);
    }

    let layer_bound = Dimension::new(u64::from(binding.layer_count()))?;
    if LayerId::new(u64::from(layer.get()), layer_bound)? != layer {
        return Err(Error::InvalidLayer);
    }
    Ok(())
}

pub(super) fn validate_request(
    binding: &ModelBinding,
    layer: LayerId,
    logits: &RouterLogits,
    token: TokenId,
    txn: &QwenStepTxn,
) -> Result<TokenLayer> {
    check_request_shape(binding, layer)?;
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

pub(in super::super) fn validate_logits(values: &[f32; EXPERTS]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

pub(super) fn route_with(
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

/// One slot of the raw top-10: a fresh in-range expert id and a finite rank weight in [0, 1] that never grows.
fn route_slot(
    expert_bound: Dimension,
    seen: &mut [bool; EXPERTS],
    (raw_id, raw_weight): (i32, f32),
    previous: Option<FiniteF32>,
) -> Result<(ExpertId, FiniteF32)> {
    let id = ExpertId::from_signed(i64::from(raw_id), expert_bound)?;
    let slot = usize::try_from(id.get()).map_err(|_| Error::InvalidExpert)?;
    if seen[slot] {
        return Err(Error::InvalidExpert);
    }
    seen[slot] = true;

    let weight = FiniteF32::new(raw_weight)?;
    if !(0.0..=1.0).contains(&weight.get()) {
        return Err(Error::InvalidDimension);
    }
    // Normalized rank weights are non-increasing. Distinct source
    // probabilities may round to equal weights, so equality stays valid.
    if previous.is_some_and(|previous| weight.get() > previous.get()) {
        return Err(Error::InvalidDimension);
    }
    Ok((id, weight))
}

/// The tail of `route_with`, shared with the Original batch router: raw CUDA ids / weights become the
/// producer-owned `RoutedExperts` only through these checks.
pub(super) fn routed_from_raw(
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
        let previous = index.checked_sub(1).map(|before| weights[before]);
        let raw = (raw_ids[index], raw_weights[index]);
        (ids[index], weights[index]) = route_slot(expert_bound, &mut seen, raw, previous)?;
    }
    Ok(RoutedExperts::new(binding, identity, ids, weights))
}
/// One row of the Original whole-window router (`MoePrefillStage::route_shared_micro`): the genuine FFN read's
/// identity and its raw top-10, checked by exactly the checks of a per-row CUDA route.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in super::super) fn route_batch_row(
    binding: &ModelBinding,
    expected: TokenLayer,
    row: &super::super::moe_prefill_batch::RouteRow,
) -> Result<RoutedExperts> {
    if row.identity != expected {
        return Err(Error::IdentityMismatch);
    }
    // The row's retained origin must be the incoming binding's own FFN read of this layer.
    row.validate_origin(&binding.identity(), expected.layer())?;
    if binding.expert_count() != EXPERTS as u32 {
        return Err(Error::InvalidDimension);
    }
    routed_from_raw(binding.identity(), binding.expert_count(), row.identity, row.ids, row.weights)
}
