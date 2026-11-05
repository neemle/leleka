//! Moved out of the parent module by STRA-338: impl OriginalMmqOutput.

#[allow(unused_imports)]
use super::*;

impl OriginalMmqOutput<'_, '_, '_> {
    /// Copy the complete finite group contiguously into Original's expert-order
    /// Dm arena. The later literal slot_dev combine follows the authentic route.
    pub fn copy_group_down_to_prompt(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, '_>,
    ) -> Result<()> {
        let layer = &*self.layer;
        let bank = layer.bank()?;
        if !read.context_matches(bank.context) || read.rows() as u32 != layer.total / 10 {
            return Err(Error::ContextMismatch);
        }
        let (dm, extent) = read.lease().span(crate::PrefillPhase::Moe, "Dm")?;
        let start = layer.bounds[layer.next] as usize;
        let count = (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize;
        let bytes = count
            .checked_mul(10240)
            .ok_or(Error::InvalidProjectionShape)?;
        let source = layer.handle(D, 0, bytes, 4)?;
        let destination = dm.checked_subspan(
            extent,
            start
                .checked_mul(10240)
                .ok_or(Error::InvalidProjectionShape)?,
            bytes,
        )?;
        if layer.arena.is_some() {
            // The grouped Down kernel already wrote the genuine expert-order Dm span.
            // Exact address equality is checked; no redundant DtoD copy is introduced.
            if source.qwen_address() != destination.qwen_address() {
                return Err(Error::InvalidProjectionShape);
            }
            return Ok(());
        }
        if source.overlaps(bytes, destination, bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let guard = bank.context.enter()?;
        let copy = bank
            .context
            .driver
            .api
            .copy_original_down_group(destination, source, bytes);
        let sync = bank.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            bank.context.poisoned.set(true);
        }
        combine(combine(copy, sync), pop)
    }

    pub fn copy_expert_down_columns_to_slots(
        &self,
        expert: usize,
        copies: &mut [(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<()> {
        let layer = &*self.layer;
        let b = layer.bank()?;
        if expert >= layer.staged || copies.is_empty() {
            return Err(Error::InvalidProjectionShape);
        }
        let start = layer.bounds[layer.next + expert] - layer.bounds[layer.next];
        let count = layer.counts[layer.next + expert];
        let source = layer.handle(
            D,
            0,
            (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize * 10240,
            4,
        )?;
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(copies.len())
            .map_err(|_| Error::HostAllocation)?;
        for (column, dest, slot) in copies.iter() {
            if *column >= count || *slot >= 10 || dest.bytes != 102400 {
                return Err(Error::InvalidProjectionShape);
            }
            if !std::ptr::eq(b.context, dest.context) {
                return Err(Error::ContextMismatch);
            }
            let dh = dest.handle.ok_or(Error::ContextPoisoned)?;
            dh.validate_projection_extent(dest.bytes, 4)?;
            for prior in &handles {
                let (whole, _, _): &(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle) =
                    prior;
                if whole.overlaps(102400, dh, 102400) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b
                .buffers
                .iter()
                .chain(layer.workspace.buffers.iter())
                .flatten()
            {
                if dh.overlaps(
                    dest.bytes,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            handles.push((
                dh,
                dh.moe_down_slot(*slot)?,
                source.checked_subspan(
                    (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize
                        * 10240,
                    (start + column) as usize * 10240,
                    10240,
                )?,
            ));
        }
        if copies.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(Error::InvalidProjectionShape);
        }
        let guard = b.context.enter()?;
        let mut copy = Ok(());
        for (_, target, source) in &handles {
            copy = b.context.driver.api.copy_moe_down(*target, *source);
            if copy.is_err() {
                break;
            }
        }
        let sync = b.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            b.context.poisoned.set(true);
        }
        combine(combine(copy, sync), pop)
    }
}
