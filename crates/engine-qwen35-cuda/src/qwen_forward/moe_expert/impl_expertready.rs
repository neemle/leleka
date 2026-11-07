//! Moved out of the parent module by STRA-338: impl ExpertReady, impl MoeExpertStage, fn execute_cuda, fn
//! execute_cuda_kar, fn kar_error.

#[allow(unused_imports)]
use super::*;

impl ExpertReady {
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn output(&self) -> &[f32] {
        &self.values
    }
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    pub(super) fn from_completed(binding: BindingIdentity, identity: TokenLayer, values: Box<[f32]>) -> Result<Self> {
        validate_values(&values, N)?;
        Ok(Self { binding, identity, values })
    }
}
fn validate_step(
    binding: &ModelBinding,
    layer: LayerId,
    route: &RoutedExperts,
    input: &ResidualReady,
    txn: &QwenStepTxn,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    route.validate_binding(&binding.identity())?;
    route.validate_for(txn.token(), txn.position(), layer)?;
    input.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
    input.identity().validate(txn.token(), txn.position(), layer)?;
    if input.identity() != route.identity() || layer.get() >= binding.layer_count() {
        return Err(Error::IdentityMismatch);
    }
    txn.validate_input(txn.token(), txn.position())?;
    validate_values(input.mixed(), N)
}
fn admit_step_resources(
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<()> {
    if let Some(cache) = cache {
        cache.prepare_step(binding, context)?;
    }
    admit_budget(context.allocated_bytes(), context.budget_bytes())
}
fn admitted_weights(binding: &ModelBinding, layer: LayerId, route: &RoutedExperts) -> Result<MoeExpertWeights> {
    let ids = std::array::from_fn(|i| route.experts()[i].get());
    // All seven descriptors and all ten IDs admitted before CUDA work.
    let weights = binding.moe_expert_weights(layer.get(), ids).map_err(binding_error)?;
    if !weights.matches(&binding.identity(), layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(weights)
}
/// The validated inputs of one expert step on the device.
struct StepCuda<'a, 'c, 'b> {
    context: &'a Context<'c>,
    binding: &'a ModelBinding,
    weights: &'a MoeExpertWeights,
    activation: &'a DeviceBuffer<'b>,
    route: &'a RoutedExperts,
}
impl StepCuda<'_, '_, '_> {
    /// The expert output and the result of closing the step-local prepared owner.
    fn dispatch(
        &self,
        input: &ResidualReady,
        layer: LayerId,
        cache: Option<&mut MoeWeightCache<'_>>,
    ) -> (Result<Box<[f32]>>, Result<()>) {
        let Self { context, binding, weights, activation, route } = *self;
        // One immutable, step-local owner only on the explicitly selected
        // cache path. It never enters the weight cache or recurrence state.
        if let Some(kar) = binding.kar_expert_source() {
            // Routed experts come from the KAR archive and never touch the MMQ
            // weight cache. The serving backend always owns a cache and hands
            // it to every step, so a present cache cannot be a reason to
            // refuse: it is simply not consulted for any expert here (the
            // shared expert takes the uncached path inside the KAR branch).
            let host = input.mixed();
            return (execute_cuda_kar(context, binding, weights, activation, route, host, (layer.get(), kar)), Ok(()));
        }
        match cache {
            Some(cache) => self.dispatch_prepared(cache),
            None => (execute_cuda(context, binding, weights, activation, route, None, None), Ok(())),
        }
    }
    fn dispatch_prepared(&self, cache: &mut MoeWeightCache<'_>) -> (Result<Box<[f32]>>, Result<()>) {
        let Self { context, binding, weights, activation, route } = *self;
        match context.prepare_routed_gate_up_q8(activation) {
            Ok(prepared) => {
                let result = execute_cuda(context, binding, weights, activation, route, Some(cache), Some(&prepared));
                // Always attempt owner close before releasing its borrowed
                // activation, including a projection/readback failure.
                let closed = prepared.close().map_err(driver_error);
                (result, closed)
            }
            Err(error) => (Err(driver_error(error)), Ok(())),
        }
    }
}
impl MoeExpertStage {
    pub(in super::super) fn execute(
        binding: &ModelBinding,
        layer: LayerId,
        route: RoutedExperts,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
        mut cache: Option<&mut MoeWeightCache<'_>>,
    ) -> Result<ExpertReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Moe);
        validate_step(binding, layer, &route, input, txn)?;
        let context = txn.cuda_context()?;
        admit_step_resources(binding, context, cache.as_deref_mut())?;
        let weights = admitted_weights(binding, layer, &route)?;
        let activation = upload_f32(context, input.mixed())?;
        let step = StepCuda { context, binding, weights: &weights, activation: &activation, route: &route };
        let (result, prepared_close) = step.dispatch(input, layer, cache);
        let activation_close = activation.release().map_err(driver_error);
        let values = result?;
        prepared_close?;
        activation_close?;
        ExpertReady::from_completed(binding.identity(), route.identity(), values)
    }
}
pub(super) fn execute_cuda(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    mut cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    if let Some(cache) = cache.as_deref_mut() {
        return execute_cuda_cached(context, binding, weights, activation, route, cache, prepared);
    }
    let mut parts = Vec::new();
    parts.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let output = expert_mlp(
            context,
            binding,
            weights,
            MoeExpertSelection::Routed { slot },
            activation,
            cache.as_deref_mut(),
            prepared,
        )?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(context, binding, weights, activation, route, &parts, cache)
}
/// Routed experts from the KAR source, then the unchanged shared expert and
/// combine. Every routed output is checked finite before it is combined.
pub(super) fn execute_cuda_kar(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    host_input: &[f32],
    (layer, kar): (u32, &KarExpertSource),
) -> Result<Box<[f32]>> {
    let mut parts = Vec::new();
    parts.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let expert = route.experts()[slot].get();
        let output = kar.routed_mlp(context, layer, expert, host_input).map_err(kar_error)?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(context, binding, weights, activation, route, &parts, None)
}
pub(super) fn kar_error(error: KarSourceError) -> Error {
    match error {
        KarSourceError::HostAllocation | KarSourceError::Budget => Error::InputAllocation,
        KarSourceError::Read => Error::InputRead,
        KarSourceError::NonFinite => Error::NonFinite,
        KarSourceError::Unsupported => Error::Unsupported(Stage::MoeExpert),
        KarSourceError::Layout(_) | KarSourceError::Level(_) | KarSourceError::Config(_) => Error::InvalidExpert,
        KarSourceError::Open | KarSourceError::Verify => Error::IdentityMismatch,
        KarSourceError::Device(_) => Error::CudaExecution,
    }
}
