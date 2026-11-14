//! Actual Original prompt-only whole three-weight upload.
//! The existing closed triplet producer is retained; this separate constructor
//! admits the actual additional Original GU formats without changing old APIs.
use super::{Context, DeviceBuffer, Error, Layout, MmqFormat, MmqWeights, Result, bytes, combine, release_triplet};
impl Context<'_> {
    pub fn mmq_original_weight_triplet(&self, formats: [MmqFormat; 3], raw: [&[u8]; 3]) -> Result<[MmqWeights<'_>; 3]> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let layouts = original_triplet_layouts(formats)?;
        let charge = validate_original_triplet_sources(&layouts, raw)?;
        if self.allocated.get().checked_add(charge).is_none_or(|n| n > self.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut staging = stage_original_triplet(&layouts, raw)?;
        let buffers = self.allocate_original_triplet(&layouts)?;
        if let Err(primary) = self.upload_original_triplet(&buffers, &mut staging) {
            // Poisoned release retains uncertain native allocations/charges;
            // completed failures attempt every owner, never publish a prefix.
            return combine(Err(primary), release_triplet(self, buffers));
        }
        let [Some(gate), Some(up), Some(down)] = buffers else {
            unreachable!("all triplet allocations completed before upload")
        };
        Ok([
            MmqWeights { context: self, format: formats[0], buffer: Some(gate) },
            MmqWeights { context: self, format: formats[1], buffer: Some(up) },
            MmqWeights { context: self, format: formats[2], buffer: Some(down) },
        ])
    }
    fn allocate_original_triplet(&self, layouts: &[Layout; 3]) -> Result<[Option<DeviceBuffer<'_>>; 3]> {
        let mut buffers: [Option<DeviceBuffer<'_>>; 3] = std::array::from_fn(|_| None);
        for (slot, layout) in layouts.iter().enumerate() {
            match self.allocate(layout.weight) {
                Ok(buffer) => buffers[slot] = Some(buffer),
                Err(primary) => return combine(Err(primary), release_triplet(self, buffers)),
            }
        }
        Ok(buffers)
    }
    fn upload_original_triplet(
        &self,
        buffers: &[Option<DeviceBuffer<'_>>; 3],
        staging: &mut [Vec<u8>; 3],
    ) -> Result<()> {
        let handles = [
            buffers[0].as_ref().and_then(|b| b.handle).ok_or(Error::ContextPoisoned)?,
            buffers[1].as_ref().and_then(|b| b.handle).ok_or(Error::ContextPoisoned)?,
            buffers[2].as_ref().and_then(|b| b.handle).ok_or(Error::ContextPoisoned)?,
        ];
        let guard = self.enter()?;
        let mut copy = Ok(());
        for (handle, padded) in handles.into_iter().zip(staging.iter()) {
            copy = self.driver.api.copy_from(handle, padded);
            if copy.is_err() {
                break;
            }
        }
        // Drain every attempted copy, including reported command errors.
        let sync = self.driver.api.synchronize();
        let restored = guard.finish();
        if sync.is_err() || restored.is_err() {
            self.poisoned.set(true);
            // Even successful synchronous-looking H2D calls are not a
            // lifetime certificate after failed completion/restoration.
            std::mem::forget(std::mem::take(staging));
        }
        combine(combine(copy, sync), restored)
    }
}
fn original_gate_up_format(format: &MmqFormat) -> bool {
    matches!(
        format,
        MmqFormat::Iq3XxsGateUp
            | MmqFormat::Iq2SGateUp
            | MmqFormat::Iq3SGateUp
            | MmqFormat::Iq4XsGateUp
            | MmqFormat::Iq4NlGateUp
    )
}
fn original_triplet_layouts(formats: [MmqFormat; 3]) -> Result<[Layout; 3]> {
    check_original_triplet_formats(formats)?;
    Ok([formats[0].layout(1)?, formats[1].layout(1)?, formats[2].layout(1)?])
}
fn stage_original_triplet(layouts: &[Layout; 3], raw: [&[u8]; 3]) -> Result<[Vec<u8>; 3]> {
    let mut staging = [bytes(layouts[0].weight)?, bytes(layouts[1].weight)?, bytes(layouts[2].weight)?];
    for (padded, source) in staging.iter_mut().zip(raw) {
        padded[..source.len()].copy_from_slice(source);
    }
    Ok(staging)
}
fn check_original_triplet_formats(formats: [MmqFormat; 3]) -> Result<()> {
    if !formats[..2].iter().all(original_gate_up_format)
        || !matches!(formats[2], MmqFormat::Iq4NlDown | MmqFormat::Q2Down)
    {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(())
}
/// Validate every source before allocating staging or entering CUDA; returns the device charge.
fn validate_original_triplet_sources(layouts: &[Layout; 3], raw: [&[u8]; 3]) -> Result<usize> {
    let mut charge = 0usize;
    for (source, layout) in raw.iter().zip(layouts) {
        if source.len() != layout.raw_weight {
            return Err(Error::InvalidProjectionShape);
        }
        if source
            .chunks_exact(layout.block_bytes)
            .any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
        {
            return Err(Error::InvalidQ8Activation);
        }
        charge = charge.checked_add(layout.weight).ok_or(Error::BudgetExceeded)?;
    }
    Ok(charge)
}
