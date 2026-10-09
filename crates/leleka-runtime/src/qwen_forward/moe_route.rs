//! STRA-166 fixed CUDA router and its producer-owned opaque products.
#![allow(dead_code)]

use super::contract::{
    Dimension, Error, ExpertId, FiniteF32, LayerId, Position, Result, Stage, TokenId, TokenLayer,
};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{Context, Error as DriverError};

const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const LOGITS_BYTES: usize = EXPERTS * std::mem::size_of::<f32>();
const IDS_BYTES: usize = SELECTED * std::mem::size_of::<i32>();
const WEIGHTS_BYTES: usize = SELECTED * std::mem::size_of::<f32>();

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
    pub(super) fn from_preceding(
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

fn validate_logits(values: &[f32; EXPERTS]) -> Result<()> {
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
        ids[index] = id;
        weights[index] = weight;
    }
    Ok(RoutedExperts::new(binding, identity, ids, weights))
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

fn map_driver_error(error: DriverError) -> Error {
    match error {
        DriverError::UnsupportedQwenOperation => Error::Unsupported(Stage::MoeRoute),
        DriverError::HostAllocation | DriverError::BudgetExceeded => Error::InputAllocation,
        DriverError::InvalidQwenShape
        | DriverError::InvalidSize
        | DriverError::ShapeMismatch { .. } => Error::InvalidDimension,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        _ => Error::CudaExecution,
    }
}

#[cfg(test)]
mod tests;
