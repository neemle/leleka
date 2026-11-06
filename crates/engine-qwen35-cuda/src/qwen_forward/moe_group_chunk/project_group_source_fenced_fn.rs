//! Moved out of the parent module by STRA-338: fn project_group_source_fenced.

#[allow(unused_imports)]
use super::*;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn source_members<'a>(rows: &'a [ChunkFfnRow], pairs: &[Pair]) -> Result<Vec<(&'a MoeExpertWeights, usize)>> {
    let mut members = Vec::new();
    members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        members.push((&rows[pair.row].row().weights, pair.slot));
    }
    Ok(members)
}

/// The source callback keeps the actual artifact RefMut for all descriptor
/// and cold-read consumers. Its mapped-error bridge preserves runtime
/// primary failures while still attempting the mandatory source finish.
/// The real cache is rechecked after the matrix loan and source loan have ended;
/// private packets still belong to execute_direct_packets on any failure.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn project_group_source_fenced<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    cache.validate(binding, context)?;
    if !cache.uses_direct_native_down_packets() {
        return Err(Error::IdentityMismatch);
    }
    let members = source_members(rows, pairs)?;
    let operation = binding.with_moe_routed_source(&members, binding_error, |source| {
        project_group_source_consumers(
            context, binding, rows, pairs, cache, prepared, scope, origins, packets, cancelled, actual, source,
        )
    });
    let health_check = cache.validate(binding, context);
    operation.and(health_check)
}
