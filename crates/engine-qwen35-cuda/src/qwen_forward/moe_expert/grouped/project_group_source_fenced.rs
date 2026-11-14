//! Fenced entry of the source-backed direct group: opens the source scope around the consumers of one expert group.
//! The mandatory source finish is attempted even after a failure and runtime primary errors are preserved; the cache
//! is rechecked after the matrix and source loans ended.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::direct_packets_fns::PacketRun;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::packet_run_project_group_direct::{DirectGroup, DirectRun};
use super::{
    ChunkFfnRow, Error, MoeExpertSelection, MoeExpertWeights, MoeWeightCache, PacketGroupMembers, Pair, Result,
    binding_error, project_group_source_consumers, validate_packet_pairs,
};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn source_members<'a>(rows: &'a [ChunkFfnRow], pairs: &[Pair]) -> Result<Vec<(&'a MoeExpertWeights, usize)>> {
    let mut members = Vec::new();
    members.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        members.push((&rows[pair.row].row().weights, pair.slot));
    }
    Ok(members)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> PacketRun<'_, '_, 'ctx, '_, '_, '_> {
    /// One expert group of the layer batch, identified by its pairs, with the weights its first pair selects.
    fn direct_group<'g>(&'g self, pairs: &'g [Pair]) -> DirectGroup<'g, 'ctx> {
        let first = pairs[0];
        let weights = &self.rows[first.row].row().weights;
        let selection = MoeExpertSelection::Routed { slot: first.slot };
        DirectGroup {
            context: self.context,
            binding: self.binding,
            rows: self.rows,
            pairs,
            scope: self.scope,
            origins: self.origins,
            weights,
            selection,
        }
    }

    /// The source callback keeps the actual artifact RefMut for all descriptor
    /// and cold-read consumers. Its mapped-error bridge preserves runtime
    /// primary failures while still attempting the mandatory source finish.
    /// The real cache is rechecked after the matrix loan and source loan have ended;
    /// private packets still belong to `PacketRun::execute` on any failure.
    pub(super) fn project_group_fenced(
        &self,
        pairs: &[Pair],
        cache: &mut MoeWeightCache<'_>,
        run: DirectRun<'_, '_, '_, 'ctx, impl FnMut() -> bool>,
    ) -> Result<()> {
        let (context, binding, rows, origins) = (self.context, self.binding, self.rows, self.origins);
        let DirectRun { actual, packets, cancelled } = run;
        validate_packet_pairs(actual, binding, PacketGroupMembers { rows, pairs, origins }, packets)?;
        cache.validate(binding, context)?;
        if !cache.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        let members = source_members(rows, pairs)?;
        let operation = binding.with_moe_routed_source(&members, binding_error, |source| {
            let consumers = DirectRun { actual, packets: &mut *packets, cancelled: &mut *cancelled };
            project_group_source_consumers(self.direct_group(pairs), cache, self.prepared, consumers, source)
        });
        let health_check = cache.validate(binding, context);
        operation.and(health_check)
    }
}
