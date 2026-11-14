//! Functions: `project_adaptive_packets`.
//! Split out of `adaptive_packets` to keep its files under the line limit.

use super::super::direct_packets_fns::PacketRun;
use super::super::packet_run_project_group_direct::DirectRun;
use super::{Error, MoeWeightCache, Result, project_inner};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

/// Project every expert group of one batch into its slot packets, then drain the ephemeral routed owner whatever the
/// outcome.
pub(in super::super) fn project_adaptive_packets<'ctx>(
    batch: &PacketRun<'_, '_, 'ctx, '_, '_, '_>,
    cache: &mut MoeWeightCache<'_>,
    run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
) -> Result<()> {
    let ephemeral = cache.ephemeral_routed_owner(batch.binding, batch.context)?;
    let operation = project_inner(batch, cache, run);
    // Every genuine pending owner is drained, including prepare/copy/cancel errors.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch).and_then(|mut owner| owner.drain());
    operation.and(cleanup)
}
