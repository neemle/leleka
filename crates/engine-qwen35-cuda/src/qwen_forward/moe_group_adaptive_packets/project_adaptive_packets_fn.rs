//! Moved out of the parent module by STRA-338: fn project_adaptive_packets.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn project_adaptive_packets<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    let ephemeral = cache.ephemeral_routed_owner(binding, context)?;
    let operation =
        project_inner(context, binding, rows, groups, cache, prepared, scope, origins, packets, cancelled, actual);
    // Every genuine pending owner is drained, including prepare/copy/cancel errors.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.drain());
    operation.and(cleanup)
}
