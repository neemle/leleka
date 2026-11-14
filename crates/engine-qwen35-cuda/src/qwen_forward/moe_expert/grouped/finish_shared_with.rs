//! Shared-expert tail of one chunk row: scalar-gate scaling of the shared expert and the weighted combine with the
//! routed Down packet, finished by a caller-supplied combine. Holds the partial owners of the row and closes every
//! one in a fixed order whatever failed; also tells whether the adaptive path serves the row.

use super::{
    BoundExpert, Context, DeviceBuffer, DownOrigin, DownProvenance, DownScope, Error, ExpertActivation, K,
    ModelBinding, MoeExpertSelection, MoeWeightCache, PreparedMoeRow, Rc, Result, cached_mlp_down,
};

/// What the shared-expert tail of one row reads besides the weight cache: the row, its activation, the Down scope and
/// the row's origin.
#[derive(Clone, Copy)]
pub(super) struct RowTail<'a, 'ctx, 'buf> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) binding: &'a ModelBinding,
    pub(super) row: &'a PreparedMoeRow,
    pub(super) activation: &'a DeviceBuffer<'buf>,
    pub(super) scope: &'a DownScope<'ctx>,
    pub(super) origin: &'a Rc<DownOrigin>,
}

/// Partial owners of the shared expert of one row; every one is closed explicitly, whatever failed.
#[derive(Default)]
struct SharedOwners<'ctx> {
    shared: Option<super::super::moe_down::RetainedDown<'ctx>>,
    scalar: Option<super::super::moe_down::RetainedScalar<'ctx>>,
    scaled: Option<super::super::moe_down::ScaledDown<'ctx>>,
    route_weights: Option<super::super::moe_down::TransportBuffer<'ctx>>,
}
impl<'ctx> SharedOwners<'ctx> {
    fn scale_shared(&mut self, tail: RowTail<'_, 'ctx, '_>, cache: &mut MoeWeightCache<'_>) -> Result<()> {
        let RowTail { context, binding, row, activation, scope, origin } = tail;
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

pub(super) fn finish_shared_with<'ctx>(
    tail: RowTail<'_, 'ctx, '_>,
    cache: &mut MoeWeightCache<'_>,
    combine: impl FnOnce(&DeviceBuffer<'_>, &super::super::moe_down::ScaledDown<'_>) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    let (row, scope) = (tail.row, tail.scope);
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if crate::qwen_forward::layer0_mmq_observation::enabled() {
        crate::qwen_forward::layer0_mmq_observation::row(row.route.identity().position().get())?;
    }
    let mut owners = SharedOwners::default();
    let operation = owners.scale_shared(tail, cache).and_then(|()| owners.combine_with(row, scope, combine));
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
