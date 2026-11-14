//! The staging step of the GPU miss queue of one adaptive packet wave.

use super::packet_wave::{GpuWave, PacketWave};
use super::{Error, MoeWeightCache, Result, Stage, binding_error};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;

impl PacketWave<'_, '_> {
    /// Stage the next GPU misses into the free ephemeral slots of the queue.
    pub(super) fn stage(
        &self,
        gpu: &mut GpuWave<'_, '_>,
        cache: &MoeWeightCache<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let (context, binding, rows) = (self.context, self.binding, self.rows);
        let owner = cache.ephemeral_routed_owner(binding, context)?;
        for (slot, directory) in gpu.slots.iter_mut().enumerate() {
            if directory.is_some() || gpu.next == gpu.misses.len() {
                continue;
            }
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let first = *gpu.misses[gpu.next].first().ok_or(Error::IdentityMismatch)?;
            let members = [(&rows[first.row].row().weights, first.slot)];
            // Source is actually validated and explicitly finished by stage before
            // the next source/CPU preparation borrows the artifact RefCell.
            binding.with_moe_routed_source(&members, binding_error, |source| {
                owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.stage(slot, binding, source, 0)
            })?;
            *directory = Some(gpu.next);
            gpu.next += 1;
        }
        Ok(())
    }
}
