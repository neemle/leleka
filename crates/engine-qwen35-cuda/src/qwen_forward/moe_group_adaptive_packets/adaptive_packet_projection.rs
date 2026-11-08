//! Moved out of the parent module by STRA-338: fn project_adaptive_packets.

#[allow(unused_imports)]
use super::*;

/// Project every expert group of one wave into the slot packets, then drain the ephemeral routed owner whatever the
/// outcome.
pub(in super::super) fn project_adaptive_packets<'ctx>(
    wave: PacketWave<'_, 'ctx>,
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'_>,
    mut run: PacketWaveRun<'_, 'ctx, '_, '_, impl FnMut() -> bool>,
) -> Result<()> {
    let ephemeral = cache.ephemeral_routed_owner(wave.binding, wave.context)?;
    let operation = project_inner(wave, groups, cache, &mut run);
    // Every genuine pending owner is drained, including prepare/copy/cancel errors.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.drain());
    operation.and(cleanup)
}
