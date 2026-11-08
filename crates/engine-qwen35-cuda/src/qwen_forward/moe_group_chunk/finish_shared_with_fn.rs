//! Moved out of the parent module by STRA-338: fn finish_shared_with, fn uses_adaptive.

#[allow(unused_imports)]
use super::*;

/// Partial owners of the shared expert of one row; every one is closed explicitly, whatever failed.
#[derive(Default)]
struct SharedOwners<'ctx> {
    shared: Option<super::super::moe_down::RetainedDown<'ctx>>,
    scalar: Option<super::super::moe_down::RetainedScalar<'ctx>>,
    scaled: Option<super::super::moe_down::ScaledDown<'ctx>>,
    route_weights: Option<super::super::moe_down::TransportBuffer<'ctx>>,
}
impl<'ctx> SharedOwners<'ctx> {
    fn scale_shared(
        &mut self,
        context: &'ctx Context<'ctx>,
        binding: &ModelBinding,
        row: &PreparedMoeRow,
        activation: &DeviceBuffer<'_>,
        cache: &mut MoeWeightCache<'_>,
        (scope, origin): (&DownScope<'ctx>, &Rc<DownOrigin>),
    ) -> Result<()> {
        let selection = MoeExpertSelection::Shared;
        self.shared = Some(
            cached_mlp_down(
                context,
                BoundExpert { binding, weights: &row.weights, selection },
                ExpertActivation { buffer: activation, prepared: None },
                cache,
                DownProvenance { scope, origin },
            )?
            .take(origin, binding, row.route.identity(), selection)?,
        );
        let scalar_weights = cache.shared_scalar(binding, &row.weights)?;
        self.scalar = Some(scope.shared_scalar(activation, scalar_weights)?);
        self.scaled = Some(
            self.shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(scope, self.scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        self.scalar.take().ok_or(Error::IdentityMismatch)?.close()
    }
    fn combine_with(
        &mut self,
        row: &PreparedMoeRow,
        scope: &DownScope<'ctx>,
        combine: impl FnOnce(&DeviceBuffer<'_>, &super::super::moe_down::ScaledDown<'_>) -> Result<Box<[f32]>>,
    ) -> Result<Box<[f32]>> {
        let values: [f32; K] = std::array::from_fn(|i| row.route.weights()[i].get());
        self.route_weights = Some(scope.upload(&values)?);
        combine(
            self.route_weights.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            self.scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    }
    /// Attempts every close in the fixed order shared, scalar, scaled, weights; the first failure is reported.
    fn close_all(self) -> Result<()> {
        let mut cleanup = Ok(());
        for next in [
            self.shared.map_or(Ok(()), |v| v.close()),
            self.scalar.map_or(Ok(()), |v| v.close()),
            self.scaled.map_or(Ok(()), |v| v.close()),
            self.route_weights.map_or(Ok(()), |v| v.close()),
        ] {
            if cleanup.is_ok() {
                cleanup = next;
            }
        }
        cleanup
    }
}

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
    let mut owners = SharedOwners::default();
    let operation = owners
        .scale_shared(context, binding, row, activation, cache, (scope, origin))
        .and_then(|()| owners.combine_with(row, scope, combine));
    scope.record(&operation);
    let cleanup = owners.close_all();
    operation.and_then(|values| cleanup.map(|()| values))
}
pub(super) fn uses_adaptive(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        cache.uses_strata_adaptive_experts()
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    {
        let _ = cache;
        false
    }
}
