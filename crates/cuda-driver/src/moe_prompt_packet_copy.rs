//! Closed byte-only copy of one genuine whole ten-slot MoE packet into a prompt row.
//! This is neither a finite-result proof nor a binding/route/transaction certificate.
use crate::{Context, DeviceBuffer, Error, Result, combine};

const PACKET_BYTES: usize = 102_400;

impl Context<'_> {
    /// Admit all whole row owners before the first copy, then drain the entire
    /// window once. This remains byte transport; no producer proof is minted.
    pub fn copy_moe_prompt_packets(
        &self,
        sources: &[&DeviceBuffer<'_>],
        destination: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !(1..=64).contains(&sources.len()) {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = sources
            .len()
            .checked_mul(PACKET_BYTES)
            .ok_or(Error::InvalidQwenShape)?;
        if !std::ptr::eq(self, destination.context) {
            return Err(Error::ContextMismatch);
        }
        if destination.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let target = destination.handle.ok_or(Error::ContextPoisoned)?;
        target.validate_projection_extent(bytes, 4)?;
        let mut copies = [None; 640];
        for (row, source) in sources.iter().enumerate() {
            if !std::ptr::eq(self, source.context) {
                return Err(Error::ContextMismatch);
            }
            if source.bytes != PACKET_BYTES {
                return Err(Error::InvalidQwenShape);
            }
            let from = source.handle.ok_or(Error::ContextPoisoned)?;
            from.validate_projection_extent(PACKET_BYTES, 4)?;
            if from.overlaps(PACKET_BYTES, target, bytes) {
                return Err(Error::OutputAliasesInput);
            }
            for previous in &sources[..row] {
                let old = previous.handle.ok_or(Error::ContextPoisoned)?;
                if from.overlaps(PACKET_BYTES, old, PACKET_BYTES) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let packet = target.checked_subspan(bytes, row * PACKET_BYTES, PACKET_BYTES)?;
            for slot in 0..10 {
                copies[row * 10 + slot] = Some((
                    packet.moe_down_slot(slot as u32)?,
                    from.moe_down_slot(slot as u32)?,
                ));
            }
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let mut copy = Ok(());
        for (target, from) in copies.into_iter().flatten() {
            copy = self.driver.api.copy_moe_down(target, from);
            if copy.is_err() {
                break;
            }
        }
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }

    /// Both actual whole allocations stay borrowed through all attempted copies,
    /// synchronization and Context restoration. The caller owns complete ten-slot
    /// producer coverage, current row authority and publication after cancellation.
    pub fn copy_moe_prompt_packet(
        &self,
        source: &DeviceBuffer<'_>,
        destination: &mut DeviceBuffer<'_>,
        total: usize,
        row: usize,
    ) -> Result<()> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, source.context) || !std::ptr::eq(self, destination.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=64).contains(&total) || row >= total {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = total
            .checked_mul(PACKET_BYTES)
            .ok_or(Error::InvalidQwenShape)?;
        if source.bytes != PACKET_BYTES || destination.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let source_handle = source.handle.ok_or(Error::ContextPoisoned)?;
        let destination_handle = destination.handle.ok_or(Error::ContextPoisoned)?;
        source_handle.validate_projection_extent(PACKET_BYTES, 4)?;
        destination_handle.validate_projection_extent(bytes, 4)?;
        if source_handle.overlaps(PACKET_BYTES, destination_handle, bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let offset = row
            .checked_mul(PACKET_BYTES)
            .ok_or(Error::InvalidQwenShape)?;
        let packet = destination_handle.checked_subspan(bytes, offset, PACKET_BYTES)?;
        // The ten private interior handles are fully admitted before any command.
        // No public subview/DeviceBuffer is fabricated and no host allocation occurs.
        let mut copies = [None; 10];
        for (slot, pair) in copies.iter_mut().enumerate() {
            *pair = Some((
                packet.moe_down_slot(slot as u32)?,
                source_handle.moe_down_slot(slot as u32)?,
            ));
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let mut copy = Ok(());
        for (target, from) in copies.into_iter().flatten() {
            copy = self.driver.api.copy_moe_down(target, from);
            if copy.is_err() {
                break;
            }
        }
        // A failed copy may report earlier work: always attempt drain AND pop.
        // Preserve the existing primary copy -> synchronize -> restore ordering.
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }
}
