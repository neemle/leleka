//! Expert-group plan of one adaptive packet wave (STRA-338 size: extract-method only).

use super::super::direct_packets_fns::PacketRun;
use super::packet_wave::PacketWave;
use super::{
    ActualSlotPacket, ChunkFfnRow, Error, ModelBinding, MoeExpertSelection, MoeWeightCache, PacketGroupMembers, Pair,
    QwenChunkTxn, Result, binding_error, validate_packet_pairs,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::LoadedArms;
/// The expert groups of one wave split into resident GPU groups, CPU miss batches and the GPU miss queue.
pub(super) struct PacketPlan<'g> {
    pub(super) residents: Vec<&'g [Pair]>,
    pub(super) distinct_misses: Vec<&'g [Pair]>,
    pub(super) misses: Vec<&'g [Pair]>,
    pub(super) gpu_misses: Vec<&'g [Pair]>,
}

impl<'g> PacketPlan<'g> {
    pub(super) fn new(groups: usize) -> Result<Self> {
        let mut residents = Vec::new();
        let mut distinct_misses = Vec::new();
        let mut misses = Vec::new();
        let mut gpu_misses = Vec::new();
        residents.try_reserve_exact(groups).map_err(|_| Error::InputAllocation)?;
        distinct_misses.try_reserve_exact(groups).map_err(|_| Error::InputAllocation)?;
        gpu_misses.try_reserve_exact(groups).map_err(|_| Error::InputAllocation)?;
        misses.try_reserve_exact(groups * 8).map_err(|_| Error::InputAllocation)?;
        Ok(Self { residents, distinct_misses, misses, gpu_misses })
    }

    /// Literal Strata row-major first occurrence. Group storage remains indexed
    /// by expert; packet combine keeps its original ten-slot f64 ordering.
    pub(super) fn classify(
        &mut self,
        batch: &PacketRun<'g, '_, '_, '_, '_, '_>,
        cache: &mut MoeWeightCache<'_>,
        packets: &[ActualSlotPacket<'_>],
    ) -> Result<()> {
        let (binding, rows, groups, origins, actual) =
            (batch.binding, batch.rows, batch.groups, batch.origins, batch.actual);
        let mut seen = [false; 512];
        for row in rows {
            for selected in row.row().route.experts() {
                let expert = selected.get() as usize;
                if expert >= groups.len() || expert >= 512 {
                    return Err(Error::InvalidExpert);
                }
                if std::mem::replace(&mut seen[expert], true) {
                    continue;
                }
                let pairs = groups[expert].as_slice();
                let members = PacketGroupMembers { rows, pairs, origins };
                validate_packet_pairs(actual, binding, members, packets)?;
                self.classify_pairs(binding, rows, pairs, cache)?;
            }
        }
        Ok(())
    }

    fn classify_pairs(
        &mut self,
        binding: &ModelBinding,
        rows: &[ChunkFfnRow],
        pairs: &'g [Pair],
        cache: &mut MoeWeightCache<'_>,
    ) -> Result<()> {
        let first = pairs[0];
        let weights = &rows[first.row].row().weights;
        if cache.strata_adaptive_resident(binding, weights, MoeExpertSelection::Routed { slot: first.slot })? {
            self.residents.push(pairs);
        } else {
            self.distinct_misses.push(pairs);
        }
        Ok(())
    }

    pub(super) fn assign_misses(
        &mut self,
        wave: &PacketWave<'_, '_>,
        cache: &MoeWeightCache<'_>,
        actual: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        if actual.is_mtp_verification()? {
            return self.assign_mtp(wave, cache);
        }
        let rows = wave.rows;
        // Prompt phase stages every used nonresident expert by actual expert ID.
        // Legacy factory remains two-slot detached copies. The separately
        // selected mapped factory owns real registered banks and16 fixed slots;
        // prompt groups preserve expert-ID order with bounded reuse waves.
        // Every pair was authenticated above; sorting allocates no directory.
        self.distinct_misses.sort_unstable_by_key(|pairs| {
            let first = pairs[0];
            rows[first.row].row().route.experts()[first.slot].get()
        });
        for pairs in &self.distinct_misses {
            self.gpu_misses.push(*pairs);
        }
        Ok(())
    }

    /// Private mode binds 141/256 explicitly. It is not an assertion that the
    /// bandwidth-adjusted live Original17 selected exactly 0.55.
    pub(super) fn assign_mtp(&mut self, wave: &PacketWave<'_, '_>, cache: &MoeWeightCache<'_>) -> Result<()> {
        let gpu_count = self.distinct_misses.len().checked_mul(141).ok_or(Error::Overflow)? / 256;
        let cpu_count = self.distinct_misses.len().checked_sub(gpu_count).ok_or(Error::Overflow)?;
        for (index, pairs) in self.distinct_misses.iter().enumerate() {
            let tail = index >= cpu_count;
            if tail && tail_eligible(wave, cache, pairs, self.gpu_misses.len())? {
                self.gpu_misses.push(*pairs);
            } else {
                for batch in pairs.chunks(8) {
                    self.misses.push(batch);
                }
            }
        }
        Ok(())
    }

    /// Actual outer wave directories coexist with owned jobs until join.
    pub(super) fn job_allowance(&self) -> Result<usize> {
        let wave_metadata = self
            .residents
            .capacity()
            .checked_add(self.misses.capacity())
            .and_then(|n| n.checked_add(self.distinct_misses.capacity()))
            .and_then(|n| n.checked_add(self.gpu_misses.capacity()))
            .and_then(|n| n.checked_mul(std::mem::size_of::<&[Pair]>()))
            .and_then(|n| n.checked_add(std::mem::size_of::<[bool; 512]>()))
            .and_then(|n| {
                n.checked_add(std::mem::size_of::<[Option<usize>; 18]>() + std::mem::size_of::<&mut [Option<usize>]>())
            })
            .ok_or(Error::Overflow)?;
        (48usize * 1024 * 1024).checked_sub(wave_metadata).ok_or(Error::InputAllocation)
    }
}

/// Whether a native tail miss may take a GPU slot. Native tail only: no replacement quota from the CPU prefix.
/// Capacity is actual allocated single16/split8 owner, not T.
pub(super) fn tail_eligible(
    wave: &PacketWave<'_, '_>,
    cache: &MoeWeightCache<'_>,
    pairs: &[Pair],
    gpu_len: usize,
) -> Result<bool> {
    if !cache.uses_mapped_expert_source()? {
        return Ok(true);
    }
    let (context, binding, rows) = (wave.context, wave.binding, wave.rows);
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    let capacity = owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.slot_count();
    if gpu_len >= capacity || pairs.len() > 64 {
        return Ok(false);
    }
    let first = pairs[0];
    let members = [(&rows[first.row].row().weights, first.slot)];
    binding.with_moe_routed_source(&members, binding_error, |source| {
        let eligible = owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.mapped_eligible(binding, source, 0)?;
        source.finish().map_err(binding_error)?;
        Ok(eligible)
    })
}
