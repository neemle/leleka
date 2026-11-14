//! Cached-weights execution of one expert row: routed Down packets, the scalar-gated shared expert and the combine.
//! Owns the partial buffers of a run and closes every one of them whatever failed, so a failure never leaks device
//! memory. Also holds the origin checks that tie a Down packet to the binding and layer that minted it.

use super::moe_down::{RetainedScalar, ScaledDown};
use super::{
    ActualDown, ActualSlotPacket, BoundExpert, Cell, Context, DeviceBuffer, DownOrigin, DownProvenance, DownScope,
    Error, ExpertActivation, K, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeWeightCache, N, PackedDown, Rc,
    Result, RetainedDown, RoutedExperts, RoutedGateUpQ8, StepCuda, TokenLayer, TransportBuffer, binding_error,
    cached_mlp_down, download_f32, driver_error, expert_mlp, upload_bytes, upload_f32, validate_values,
};

/// Shared scalar gate of the shared expert: the scalar buffer plus the uncached path's owned weight upload.
fn shared_scalar_buffers<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<(DeviceBuffer<'ctx>, Option<DeviceBuffer<'ctx>>)> {
    let owned_scalar;
    let scalar_weights = match cache {
        Some(cache) => {
            owned_scalar = None;
            cache.shared_scalar(binding, weights)?
        }
        None => {
            let bytes = binding.moe_shared_scalar(weights).map_err(binding_error)?;
            owned_scalar = Some(upload_bytes(context, &bytes)?);
            owned_scalar.as_ref().ok_or(Error::IdentityMismatch)?
        }
    };
    let mut scalar = context.allocate(4).map_err(driver_error)?;
    context.moe_shared_scalar_f32_bf16(activation, scalar_weights, &mut scalar).map_err(driver_error)?;
    let scalar_value = download_f32(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    Ok((scalar, owned_scalar))
}
fn release_shared_inputs(
    owned_scalar: Option<DeviceBuffer<'_>>,
    scalar: DeviceBuffer<'_>,
    shared_input: DeviceBuffer<'_>,
) -> Result<()> {
    if let Some(buffer) = owned_scalar {
        buffer.release().map_err(driver_error)?;
    }
    for buffer in [scalar, shared_input] {
        buffer.release().map_err(driver_error)?;
    }
    Ok(())
}
/// The shared expert output scaled by its scalar gate, read back and finite-checked.
fn scaled_shared<'ctx>(
    context: &'ctx Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    mut cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<DeviceBuffer<'ctx>> {
    let expert = BoundExpert { binding, weights, selection: MoeExpertSelection::Shared };
    let shared =
        expert_mlp(context, expert, ExpertActivation { buffer: activation, prepared: None }, cache.as_deref_mut())?;
    let shared_input = upload_f32(context, &shared)?;
    let (scalar, owned_scalar) = shared_scalar_buffers(context, binding, weights, activation, cache)?;
    let mut scaled = context.allocate(N * 4).map_err(driver_error)?;
    context.moe_shared_scale_f32(&shared_input, &scalar, &mut scaled).map_err(driver_error)?;
    download_f32(&scaled, N)?;
    release_shared_inputs(owned_scalar, scalar, shared_input)?;
    Ok(scaled)
}
/// Shared expert, router-weighted combine and readback over already computed
/// routed expert outputs (`parts` is K*N values in router slot order).
pub(super) fn finish_with_parts(
    step: &StepCuda<'_, '_, '_>,
    parts: &[f32],
    cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let StepCuda { context, binding, weights, activation, route } = *step;
    let scaled = scaled_shared(context, binding, weights, activation, cache)?;
    let parts = upload_f32(context, &parts)?;
    let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
    let route_weights = upload_f32(context, &route_values)?;
    let mut output = context.allocate(N * 4).map_err(driver_error)?;
    // Source default DOUBLE accumulation; shared already scalar-scaled.
    context.moe_combine_f64(&parts, &route_weights, &scaled, &mut output).map_err(driver_error)?;
    let result = download_f32(&output, N)?;
    for buffer in [output, route_weights, parts, scaled] {
        buffer.release().map_err(driver_error)?;
    }
    Ok(result)
}
impl<'ctx> ActualSlotPacket<'ctx> {
    pub(super) fn validate(&self, origin: &Rc<DownOrigin>, binding: &ModelBinding, identity: TokenLayer) -> Result<()> {
        if !Rc::ptr_eq(&self.origin, origin)
            || !self.origin.binding.matches(&binding.identity())
            || self.origin.identity != identity
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl<'ctx> ActualDown<'ctx> {
    pub(super) fn take(
        self,
        origin: &Rc<DownOrigin>,
        binding: &ModelBinding,
        identity: TokenLayer,
        selection: MoeExpertSelection,
    ) -> Result<RetainedDown<'ctx>> {
        if !Rc::ptr_eq(&self.origin, origin)
            || !self.origin.binding.matches(&binding.identity())
            || self.origin.identity != identity
            || self.selection != selection
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(self.output.values(), N)?;
        Ok(self.output)
    }
}
/// Everything one cached execution reads: the validated inputs and its step-local scope.
struct CachedRun<'a, 'ctx, 'b, 'q> {
    context: &'ctx Context<'ctx>,
    binding: &'a ModelBinding,
    weights: &'a MoeExpertWeights,
    activation: &'a DeviceBuffer<'b>,
    route: &'a RoutedExperts,
    prepared: Option<&'a RoutedGateUpQ8<'q>>,
    scope: &'a DownScope<'ctx>,
    origin: &'a Rc<DownOrigin>,
}
impl<'ctx> CachedRun<'_, 'ctx, '_, '_> {
    fn down(
        &self,
        selection: MoeExpertSelection,
        cache: &mut MoeWeightCache<'_>,
        prepared: Option<&RoutedGateUpQ8<'_>>,
    ) -> Result<ActualDown<'ctx>> {
        let expert = BoundExpert { binding: self.binding, weights: self.weights, selection };
        let activation = ExpertActivation { buffer: self.activation, prepared };
        let provenance = DownProvenance { scope: self.scope, origin: self.origin };
        cached_mlp_down(self.context, expert, activation, cache, provenance)
    }
    fn take(&self, down: ActualDown<'ctx>, selection: MoeExpertSelection) -> Result<RetainedDown<'ctx>> {
        down.take(self.origin, self.binding, self.route.identity(), selection)
    }
}
/// Partial owners of one cached execution; every one is closed explicitly, whatever failed.
#[derive(Default)]
struct CachedOwners<'ctx> {
    parts: Option<PackedDown<'ctx>>,
    shared: Option<RetainedDown<'ctx>>,
    scalar: Option<RetainedScalar<'ctx>>,
    scaled: Option<ScaledDown<'ctx>>,
    route_weights: Option<TransportBuffer<'ctx>>,
}
impl<'ctx> CachedOwners<'ctx> {
    fn run(&mut self, run: &CachedRun<'_, 'ctx, '_, '_>, cache: &mut MoeWeightCache<'_>) -> Result<Box<[f32]>> {
        self.pack_routed(run, cache)?;
        self.scale_shared(run, cache)?;
        self.combine(run)
    }
    fn pack_routed(&mut self, run: &CachedRun<'_, 'ctx, '_, '_>, cache: &mut MoeWeightCache<'_>) -> Result<()> {
        // Charge the single destination before any cache miss/eviction, so
        // the existing Context-aware room policy accounts for its lifetime.
        self.parts = Some(PackedDown::new(run.scope)?);
        for slot in 0..K {
            let selection = MoeExpertSelection::Routed { slot };
            let down = run.down(selection, cache, run.prepared)?;
            self.parts.as_mut().ok_or(Error::IdentityMismatch)?.pack(run.scope, run.take(down, selection)?)?;
        }
        Ok(())
    }
    fn scale_shared(&mut self, run: &CachedRun<'_, 'ctx, '_, '_>, cache: &mut MoeWeightCache<'_>) -> Result<()> {
        let selection = MoeExpertSelection::Shared;
        self.shared = Some(run.take(run.down(selection, cache, None)?, selection)?);
        let scalar_weights = cache.shared_scalar(run.binding, run.weights)?;
        self.scalar = Some(run.scope.shared_scalar(run.activation, scalar_weights)?);
        self.scaled = Some(
            self.shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(run.scope, self.scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        self.scalar.take().ok_or(Error::IdentityMismatch)?.close()
    }
    fn combine(&mut self, run: &CachedRun<'_, 'ctx, '_, '_>) -> Result<Box<[f32]>> {
        let route_values: [f32; K] = std::array::from_fn(|i| run.route.weights()[i].get());
        self.route_weights = Some(run.scope.upload(&route_values)?);
        self.parts.as_ref().ok_or(Error::IdentityMismatch)?.combine(
            run.scope,
            self.route_weights.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            self.scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    }
    /// Attempts every partial owner explicitly before a primary is selected, in the fixed order shared, scalar,
    /// weights, parts, scaled; the caller still fences cache use on a transport failure before surfacing the primary.
    fn close_all(self) -> [Result<()>; 5] {
        [
            self.shared.map_or(Ok(()), |owner| owner.close()),
            self.scalar.map_or(Ok(()), |owner| owner.close()),
            self.route_weights.map_or(Ok(()), |owner| owner.close()),
            self.parts.map_or(Ok(()), |owner| owner.close()),
            self.scaled.map_or(Ok(()), |owner| owner.close()),
        ]
    }
}
pub(super) fn execute_cuda_cached(
    step: &StepCuda<'_, '_, '_>,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    let StepCuda { context, binding, weights, activation, route } = *step;
    cache.validate(binding, context)?;
    route.validate_binding(&binding.identity())?;
    if !weights.matches(&binding.identity(), route.identity().layer().get()) {
        return Err(Error::IdentityMismatch);
    }
    let origin = Rc::new(DownOrigin { binding: binding.identity(), identity: route.identity() });
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, Rc::clone(&failed));
    let run = CachedRun { context, binding, weights, activation, route, prepared, scope: &scope, origin: &origin };
    let mut owners = CachedOwners::default();
    let result = owners.run(&run, cache);
    scope.record(&result);
    let closes = owners.close_all();
    if failed.get() {
        cache.note_transport_failure();
    }
    let values = result?;
    closes.into_iter().collect::<Result<()>>()?;
    Ok(values)
}
