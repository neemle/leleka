//! Output side of an original grouped MMQ layer: copies the finite Down group, or single expert columns, into the
//! prompt Dm arena or Down slots, after proving shapes, owners, extents and non-overlap.

use super::{
    Context, D, DeviceBuffer, Error, GroupWidths, OriginalGroupBank, OriginalMmqLayer, OriginalMmqOutput, Result,
    combine, ffi,
};

impl OriginalMmqOutput<'_, '_, '_> {
    /// Copy the complete finite group contiguously into Original's expert-order
    /// Dm arena. The later literal slot_dev combine follows the authentic route.
    pub fn copy_group_down_to_prompt(&self, read: &crate::OriginalDeviceGrRead<'_, '_, '_>) -> Result<()> {
        let layer = &*self.layer;
        let bank = layer.bank()?;
        if !read.context_matches(bank.context) || read.rows() as u32 != layer.total / GroupWidths::active().used() {
            return Err(Error::ContextMismatch);
        }
        let (dm, extent) = read.lease().span(crate::PrefillPhase::Moe, "Dm")?;
        let (source, destination, bytes) = layer.group_down_spans(dm, extent)?;
        if layer.arena.is_some() {
            return Self::check_arena_destination(source, destination);
        }
        if source.overlaps(bytes, destination, bytes) {
            return Err(Error::OutputAliasesInput);
        }
        copy_and_drain(bank.context, || bank.context.driver.api.copy_original_down_group(destination, source, bytes))
    }
    /// The grouped Down kernel already wrote the genuine expert-order Dm span.
    /// Exact address equality is checked; no redundant DtoD copy is introduced.
    fn check_arena_destination(source: ffi::BufferHandle, destination: ffi::BufferHandle) -> Result<()> {
        if source.qwen_address() != destination.qwen_address() {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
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
        let rows = (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize;
        let group_bytes = GroupWidths::active().hidden_bytes(rows);
        let source = layer.handle(D, 0, group_bytes, 4)?;
        let handles = layer.down_column_handles(b, (source, group_bytes), (start, count), copies)?;
        if copies.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(Error::InvalidProjectionShape);
        }
        copy_and_drain(b.context, || copy_down_columns(&b.context.driver.api, &handles))
    }
}

type DownColumn = (ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle);

/// Run `copy` with the context current, then synchronize and restore; any failure poisons the context.
fn copy_and_drain(context: &Context<'_>, copy: impl FnOnce() -> Result<()>) -> Result<()> {
    let guard = context.enter()?;
    let copy = copy();
    let sync = context.driver.api.synchronize();
    let pop = guard.finish();
    if copy.is_err() || sync.is_err() || pop.is_err() {
        context.poisoned.set(true);
    }
    combine(combine(copy, sync), pop)
}

/// Copy every column in order; the first failure stops the copies.
fn copy_down_columns(api: &ffi::Api, handles: &[DownColumn]) -> Result<()> {
    let mut copy = Ok(());
    for (_, target, source) in handles {
        copy = api.copy_moe_down(*target, *source);
        if copy.is_err() {
            break;
        }
    }
    copy
}

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// (Down source of the group, its span in the prompt Dm arena, bytes) of the staged group.
    fn group_down_spans(
        &self,
        dm: ffi::BufferHandle,
        extent: usize,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, usize)> {
        let start = self.bounds[self.next] as usize;
        let count = (self.bounds[self.next + self.staged] - self.bounds[self.next]) as usize;
        let row_bytes = GroupWidths::active().hidden_bytes(1);
        let bytes = count.checked_mul(row_bytes).ok_or(Error::InvalidProjectionShape)?;
        let source = self.handle(D, 0, bytes, 4)?;
        let destination =
            dm.checked_subspan(extent, start.checked_mul(row_bytes).ok_or(Error::InvalidProjectionShape)?, bytes)?;
        Ok((source, destination, bytes))
    }
    /// (whole destination, its Down slot, the column's source span) of every requested copy.
    fn down_column_handles(
        &self,
        b: &OriginalGroupBank<'ctx>,
        (source, group_bytes): (ffi::BufferHandle, usize),
        (start, count): (u32, u32),
        copies: &[(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<Vec<DownColumn>> {
        let mut handles = Vec::new();
        handles.try_reserve_exact(copies.len()).map_err(|_| Error::HostAllocation)?;
        let row_bytes = GroupWidths::active().hidden_bytes(1);
        for (column, dest, slot) in copies.iter() {
            let dh = self.check_down_destination(b, dest, (*column, *slot, count), &handles)?;
            handles.push((
                dh,
                dh.moe_down_slot(*slot)?,
                source.checked_subspan(group_bytes, (start + column) as usize * row_bytes, row_bytes)?,
            ));
        }
        Ok(handles)
    }
    /// The device handle of a Down destination once its shape, owner, extent and non-overlap are proven.
    fn check_down_destination(
        &self,
        b: &OriginalGroupBank<'ctx>,
        dest: &DeviceBuffer<'_>,
        (column, slot, count): (u32, u32, u32),
        prior: &[DownColumn],
    ) -> Result<ffi::BufferHandle> {
        let w = GroupWidths::active();
        if column >= count || slot >= w.used() || dest.bytes != w.down_slots_bytes() {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(b.context, dest.context) {
            return Err(Error::ContextMismatch);
        }
        let dh = dest.handle.ok_or(Error::ContextPoisoned)?;
        dh.validate_projection_extent(dest.bytes, 4)?;
        self.reject_down_overlaps(b, dh, dest.bytes, prior)?;
        Ok(dh)
    }
    fn reject_down_overlaps(
        &self,
        b: &OriginalGroupBank<'ctx>,
        dh: ffi::BufferHandle,
        bytes: usize,
        prior: &[DownColumn],
    ) -> Result<()> {
        for (whole, _, _) in prior {
            if whole.overlaps(102400, dh, 102400) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for owner in b.buffers.iter().chain(self.workspace.buffers.iter()).flatten() {
            if dh.overlaps(bytes, owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
