//! Entry that projects every expert group of one chunk batch into its slot packets on the adaptive path.
//! It owns the ephemeral routed owner for the call and drains it whatever the outcome, so no pending expert transfer
//! outlives the batch, including after a prepare, copy or cancel error.

use super::super::direct_packets_fns::PacketRun;
use super::super::packet_run_project_group_direct::DirectRun;
use super::{Error, MoeWeightCache, Result, project_inner};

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
