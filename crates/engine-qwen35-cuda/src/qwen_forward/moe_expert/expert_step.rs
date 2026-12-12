//! Entry of one MoE expert step: validates the FFN row, uploads the activation and dispatches the routed experts and
//! the shared expert (weight cache, KAR archive or uncached diagnostic) into an `ExpertReady` row. All descriptors
//! and expert ids are admitted before any CUDA work; the activation and the prepared owner are released whatever the
//! dispatch result, and the dispatch error wins over cleanup errors.

use super::{
    BindingIdentity, BoundExpert, Context, DeviceBuffer, Error, ExpertActivation, ExpertReady, GrRole, K,
    KarExpertSource, KarSourceError, LayerId, ModelBinding, MoeExpertSelection, MoeExpertStage, MoeExpertWeights,
    MoeWeightCache, N, QwenStepTxn, ResidualReady, Result, RoutedExperts, RoutedGateUpQ8, Stage, TokenLayer,
    admit_budget, binding_error, driver_error, execute_cuda_cached, expert_mlp, finish_with_parts, upload_f32,
    validate_values,
};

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
    let ids = route.experts().iter().map(|expert| expert.get()).collect::<Vec<u32>>();
    // All seven descriptors and all ten IDs admitted before CUDA work.
    let weights = binding.moe_expert_weights(layer.get(), &ids).map_err(binding_error)?;
    if !weights.matches(&binding.identity(), layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(weights)
}
/// The validated inputs of one expert step on the device.
pub(super) struct StepCuda<'a, 'c, 'b> {
    pub(super) context: &'a Context<'c>,
    pub(super) binding: &'a ModelBinding,
    pub(super) weights: &'a MoeExpertWeights,
    pub(super) activation: &'a DeviceBuffer<'b>,
    pub(super) route: &'a RoutedExperts,
}
/// The FFN row of one layer handed to its experts: the layer, the routed experts chosen for it (consumed) and the
/// residual that feeds them.
pub(in super::super) struct ExpertRowRequest<'a> {
    pub(in super::super) layer: LayerId,
    pub(in super::super) route: RoutedExperts,
    pub(in super::super) input: &'a ResidualReady,
}
impl StepCuda<'_, '_, '_> {
    /// The expert output and the result of closing the step-local prepared owner.
    fn dispatch(
        &self,
        input: &ResidualReady,
        layer: LayerId,
        cache: Option<&mut MoeWeightCache<'_>>,
    ) -> (Result<Box<[f32]>>, Result<()>) {
        let binding = self.binding;
        // One immutable, step-local owner only on the explicitly selected
        // cache path. It never enters the weight cache or recurrence state.
        if let Some(kar) = binding.kar_expert_source() {
            // Routed experts come from the KAR archive and never touch the MMQ
            // weight cache. The serving backend always owns a cache and hands
            // it to every step, so a present cache cannot be a reason to
            // refuse: it is simply not consulted for any expert here (the
            // shared expert takes the uncached path inside the KAR branch).
            let host = input.mixed();
            return (execute_cuda_kar(self, host, layer.get(), kar), Ok(()));
        }
        match cache {
            Some(cache) => self.dispatch_prepared(cache),
            None => (execute_cuda(self, None, None), Ok(())),
        }
    }
    fn dispatch_prepared(&self, cache: &mut MoeWeightCache<'_>) -> (Result<Box<[f32]>>, Result<()>) {
        match self.context.prepare_routed_gate_up_q8(self.activation) {
            Ok(prepared) => {
                let result = execute_cuda(self, Some(cache), Some(&prepared));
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
        request: ExpertRowRequest<'_>,
        txn: &mut QwenStepTxn,
        mut cache: Option<&mut MoeWeightCache<'_>>,
    ) -> Result<ExpertReady> {
        let ExpertRowRequest { layer, route, input } = request;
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
    step: &StepCuda<'_, '_, '_>,
    mut cache: Option<&mut MoeWeightCache<'_>>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    let StepCuda { context, binding, weights, activation, .. } = *step;
    if let Some(cache) = cache.as_deref_mut() {
        return execute_cuda_cached(step, cache, prepared);
    }
    let mut parts = Vec::new();
    parts.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let expert = BoundExpert { binding, weights, selection: MoeExpertSelection::Routed { slot } };
        let output =
            expert_mlp(context, expert, ExpertActivation { buffer: activation, prepared }, cache.as_deref_mut())?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(step, &parts, cache)
}
/// Routed experts from the KAR source, then the unchanged shared expert and
/// combine. Every routed output is checked finite before it is combined.
pub(super) fn execute_cuda_kar(
    step: &StepCuda<'_, '_, '_>,
    host_input: &[f32],
    layer: u32,
    kar: &KarExpertSource,
) -> Result<Box<[f32]>> {
    let StepCuda { context, route, .. } = *step;
    let mut parts = Vec::new();
    parts.try_reserve_exact(K * N).map_err(|_| Error::InputAllocation)?;
    for slot in 0..K {
        let expert = route.experts()[slot].get();
        let output = kar.routed_mlp(context, layer, expert, host_input).map_err(kar_error)?;
        validate_values(&output, N)?;
        parts.extend_from_slice(&output);
    }
    finish_with_parts(step, &parts, None)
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
