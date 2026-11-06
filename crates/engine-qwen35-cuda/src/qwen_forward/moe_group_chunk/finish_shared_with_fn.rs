//! Moved out of the parent module by STRA-338: fn finish_shared_with, fn uses_adaptive.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_shared_with<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
    combine: impl FnOnce(&DeviceBuffer<'_>, &super::super::moe_down::ScaledDown<'_>) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if crate::qwen_forward::layer0_mmq_observation::enabled() {
        crate::qwen_forward::layer0_mmq_observation::row(row.route.identity().position().get())?;
    }
    let selection = MoeExpertSelection::Shared;
    let mut shared = None;
    let mut scalar = None;
    let mut scaled = None;
    let mut route_weights = None;
    let operation = (|| {
        shared = Some(
            cached_mlp_down(
                context,
                binding,
                &row.weights,
                selection,
                activation,
                cache,
                None,
                scope,
                origin,
            )?
            .take(origin, binding, row.route.identity(), selection)?,
        );
        let scalar_weights = cache.shared_scalar(binding, &row.weights)?;
        scalar = Some(scope.shared_scalar(activation, scalar_weights)?);
        scaled = Some(
            shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(scope, scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        scalar.take().ok_or(Error::IdentityMismatch)?.close()?;
        let values: [f32; K] = std::array::from_fn(|i| row.route.weights()[i].get());
        route_weights = Some(scope.upload(&values)?);
        combine(
            route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .buffer()?,
            scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for next in [
        shared.map_or(Ok(()), |v| v.close()),
        scalar.map_or(Ok(()), |v| v.close()),
        scaled.map_or(Ok(()), |v| v.close()),
        route_weights.map_or(Ok(()), |v| v.close()),
    ] {
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and_then(|values| cleanup.map(|()| values))
}

pub(super) fn uses_adaptive(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    { cache.uses_strata_adaptive_experts() }
    #[cfg(not(all(any(target_os="linux",target_os="windows"),target_arch="x86_64")))]
    { let _ = cache; false }
}
