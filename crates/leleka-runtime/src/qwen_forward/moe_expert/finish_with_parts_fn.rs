//! Moved out of the parent module by STRA-338: fn finish_with_parts, impl ActualSlotPacket, impl ActualDown, fn execute_cuda_cached.

#[allow(unused_imports)]
use super::*;

/// Shared expert, router-weighted combine and readback over already computed
/// routed expert outputs (`parts` is K*N values in router slot order).
pub(super) fn finish_with_parts(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    parts: &[f32],
    mut cache: Option<&mut MoeWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let shared = expert_mlp(
        context,
        binding,
        weights,
        MoeExpertSelection::Shared,
        activation,
        cache.as_deref_mut(),
        None,
    )?;
    let shared_input = upload_f32(context, &shared)?;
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
    context
        .moe_shared_scalar_f32_bf16(activation, scalar_weights, &mut scalar)
        .map_err(driver_error)?;
    let scalar_value = download_f32(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    let mut scaled = context.allocate(N * 4).map_err(driver_error)?;
    context
        .moe_shared_scale_f32(&shared_input, &scalar, &mut scaled)
        .map_err(driver_error)?;
    download_f32(&scaled, N)?;
    if let Some(buffer) = owned_scalar {
        buffer.release().map_err(driver_error)?;
    }
    for buffer in [scalar, shared_input] {
        buffer.release().map_err(driver_error)?;
    }
    let parts = upload_f32(context, &parts)?;
    let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
    let route_weights = upload_f32(context, &route_values)?;
    let mut output = context.allocate(N * 4).map_err(driver_error)?;
    // Source default DOUBLE accumulation; shared already scalar-scaled.
    context
        .moe_combine_f64(&parts, &route_weights, &scaled, &mut output)
        .map_err(driver_error)?;
    let result = download_f32(&output, N)?;
    for buffer in [output, route_weights, parts, scaled] {
        buffer.release().map_err(driver_error)?;
    }
    Ok(result)
}
impl<'ctx> ActualSlotPacket<'ctx> {
    pub(super) fn validate(&self, origin: &Rc<DownOrigin>, binding: &ModelBinding,
        identity: TokenLayer) -> Result<()> {
        if !Rc::ptr_eq(&self.origin, origin)
            || !self.origin.binding.matches(&binding.identity())
            || self.origin.identity != identity
        { return Err(Error::IdentityMismatch); }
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
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_cuda_cached(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    activation: &DeviceBuffer<'_>,
    route: &RoutedExperts,
    cache: &mut MoeWeightCache<'_>,
    prepared: Option<&RoutedGateUpQ8<'_>>,
) -> Result<Box<[f32]>> {
    cache.validate(binding, context)?;
    route.validate_binding(&binding.identity())?;
    if !weights.matches(&binding.identity(), route.identity().layer().get()) {
        return Err(Error::IdentityMismatch);
    }
    let origin = Rc::new(DownOrigin {
        binding: binding.identity(),
        identity: route.identity(),
    });
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, Rc::clone(&failed));
    let mut parts = None;
    let mut shared = None;
    let mut scalar = None;
    let mut scaled = None;
    let mut route_weights = None;
    let result = (|| {
        // Charge the single destination before any cache miss/eviction, so
        // the existing Context-aware room policy accounts for its lifetime.
        parts = Some(PackedDown::new(&scope)?);
        for slot in 0..K {
            let selection = MoeExpertSelection::Routed { slot };
            let down = cached_mlp_down(
                context, binding, weights, selection, activation, cache, prepared, &scope, &origin,
            )?;
            parts.as_mut().ok_or(Error::IdentityMismatch)?.pack(
                &scope,
                down.take(&origin, binding, route.identity(), selection)?,
            )?;
        }
        let selection = MoeExpertSelection::Shared;
        shared = Some(
            cached_mlp_down(
                context, binding, weights, selection, activation, cache, None, &scope, &origin,
            )?
            .take(&origin, binding, route.identity(), selection)?,
        );
        let scalar_weights = cache.shared_scalar(binding, weights)?;
        scalar = Some(scope.shared_scalar(activation, scalar_weights)?);
        scaled = Some(
            shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(&scope, scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        scalar.take().ok_or(Error::IdentityMismatch)?.close()?;
        let route_values: [f32; K] = std::array::from_fn(|i| route.weights()[i].get());
        route_weights = Some(scope.upload(&route_values)?);
        parts.as_ref().ok_or(Error::IdentityMismatch)?.combine(
            &scope,
            route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .buffer()?,
            scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    })();
    scope.record(&result);
    // Attempt every partial owner explicitly before selecting a primary.
    let shared_close = shared.map_or(Ok(()), |owner| owner.close());
    let scalar_close = scalar.map_or(Ok(()), |owner| owner.close());
    let weights_close = route_weights.map_or(Ok(()), |owner| owner.close());
    let parts_close = parts.map_or(Ok(()), |owner| owner.close());
    let scaled_close = scaled.map_or(Ok(()), |owner| owner.close());
    // Preserve the primary numeric error while fencing future cache use.
    if failed.get() {
        cache.note_transport_failure();
    }
    let values = result?;
    shared_close?;
    scalar_close?;
    weights_close?;
    parts_close?;
    scaled_close?;
    Ok(values)
}
