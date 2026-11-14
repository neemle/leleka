//! Producer-owned router products and the route entry points of `MoeRouteStage`.
//! `RouterLogits` and `RoutedExperts` can be made only by the router producer for one token, layer and binding; the
//! stage routes from the typed FFN read, through the retained router scratch or the closed CUDA operation.

use super::{
    BindingIdentity, COLUMNS, Context, DenseWeightCache, EXPERTS, Error, ExpertId, FiniteF32, GrRole, LayerId,
    ModelBinding, MoeRouteStage, MoeRouteWeights, PROJECTION_BYTES, Position, QwenStepTxn, ResidualReady, Result,
    RoutedExperts, RouterInput, RouterLogits, SELECTED, TokenId, TokenLayer, binding_error, project_logits, route_with,
    run_cuda, validate_logits, validate_request,
};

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
        Ok(Self { binding: binding.identity(), identity: TokenLayer::new(token, position, layer), values })
    }

    #[cfg(test)]
    pub(super) fn fixture(
        binding: BindingIdentity,
        token: TokenId,
        position: Position,
        layer: LayerId,
        values: [f32; EXPERTS],
    ) -> Result<Self> {
        validate_logits(&values)?;
        Ok(Self { binding, identity: TokenLayer::new(token, position, layer), values })
    }
}
impl RoutedExperts {
    pub(super) fn new(
        binding: BindingIdentity,
        identity: TokenLayer,
        experts: [ExpertId; SELECTED],
        weights: [FiniteF32; SELECTED],
    ) -> Self {
        Self { binding, identity, experts, weights }
    }

    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }

    pub(in super::super) fn experts(&self) -> &[ExpertId; SELECTED] {
        &self.experts
    }

    pub(in super::super) fn weights(&self) -> &[FiniteF32; SELECTED] {
        &self.weights
    }

    pub(in super::super) fn validate_for(&self, token: TokenId, position: Position, layer: LayerId) -> Result<()> {
        self.identity.validate(token, position, layer)
    }

    pub(in super::super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        if self.binding.matches(binding) { Ok(()) } else { Err(Error::IdentityMismatch) }
    }
}

fn validate_ffn_inputs(
    binding: &ModelBinding,
    layer: LayerId,
    residual: &ResidualReady,
    txn: &QwenStepTxn,
) -> Result<TokenLayer> {
    txn.validate_binding(&binding.identity())?;
    if layer.get() >= binding.layer_count() {
        return Err(Error::InvalidLayer);
    }
    if binding.expert_count() != EXPERTS as u32 || binding.expert_used_count() != SELECTED as u32 {
        return Err(Error::InvalidDimension);
    }
    residual.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
    let identity = residual.identity();
    identity.validate(txn.token(), txn.position(), layer)?;
    txn.validate_input(identity.token(), identity.position())?;
    validate_activation(residual.mixed())?;
    Ok(identity)
}

fn admitted_route_weights(binding: &ModelBinding, layer: LayerId, context: &Context<'_>) -> Result<MoeRouteWeights> {
    admit_projection_budget(context.allocated_bytes(), context.budget_bytes())?;
    let weights = binding.moe_route_weights(layer.get()).map_err(binding_error)?;
    if !weights.matches(&binding.identity(), layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(weights)
}

fn logits_from_values(
    binding: &ModelBinding,
    layer: LayerId,
    identity: TokenLayer,
    values: [f32; EXPERTS],
) -> Result<RouterLogits> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if super::super::oracle_capture::enabled() {
        super::super::oracle_capture::stage_current("router_logits", &values)?;
    }
    RouterLogits::from_preceding(binding, identity.token(), identity.position(), layer, values)
}

impl MoeRouteStage {
    /// Routes through the retained router scratch: its own projection, routing and completion fence.
    fn route_leased(
        binding: &ModelBinding,
        layer: LayerId,
        identity: TokenLayer,
        txn: &QwenStepTxn,
        mut lease: crate::qwen_forward::router_scratch::RouterLease<'_, '_>,
    ) -> Result<RoutedExperts> {
        let values = lease.project()?;
        let logits = logits_from_values(binding, layer, identity, values)?;
        let current = validate_request(binding, layer, &logits, identity.token(), txn)?;
        let routed =
            route_with(binding.identity(), binding.expert_count(), &logits, current, |values| lease.route(values))?;
        lease.complete()?;
        Ok(routed)
    }

    /// Native-profile router projection from the exact typed FFN GR read.
    pub(in super::super) fn route_from_ffn(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &ResidualReady,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<RoutedExperts> {
        let identity = validate_ffn_inputs(binding, layer, residual, txn)?;
        let context = txn.cuda_context()?;
        let weights = admitted_route_weights(binding, layer, context)?;
        if let Some(cache) = cache
            && let Some(lease) = cache.router_scratch(binding, context, residual)?
        {
            return Self::route_leased(binding, layer, identity, txn, lease);
        }
        let input = RouterInput { layer: layer.get(), activation: residual.mixed() };
        let values = project_logits(context, binding, &weights, input, cache)?;
        let logits = logits_from_values(binding, layer, identity, values)?;
        Self::route(binding, layer, &logits, identity.token(), txn)
    }
    /// Route one token using the closed, fixed CUDA Driver operation. The
    /// transaction owns the device context; no kernel name or geometry is
    /// supplied here. All products remain local until output validation ends.
    pub(in super::super) fn route(
        binding: &ModelBinding,
        layer: LayerId,
        logits: &RouterLogits,
        token: TokenId,
        txn: &mut QwenStepTxn,
    ) -> Result<RoutedExperts> {
        let identity = validate_request(binding, layer, logits, token, txn)?;
        let context = txn.cuda_context()?;
        route_with(binding.identity(), binding.expert_count(), logits, identity, |values| run_cuda(context, values))
    }
}

pub(in super::super) fn validate_activation(values: &[f32]) -> Result<()> {
    if values.len() != COLUMNS {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

pub(super) fn admit_projection_budget(allocated: usize, budget: usize) -> Result<()> {
    let charge = allocated.checked_add(PROJECTION_BYTES).ok_or(Error::Overflow)?;
    if charge > budget {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
