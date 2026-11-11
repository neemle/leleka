//! Bounded duplicated FP16 MTP KV ring. No attention arithmetic or raw views.
use crate::{Context, DeviceBuffer, Error, Result, combine};
const WINDOW: usize = 32768;
const ROW: usize = 1024;
pub(super) const HALF_RING_BYTES: usize = 2 * WINDOW * ROW;
/// Both mirrored halves stay owned through every synchronized attention call.
pub struct MtpDenseKvRing<'ctx> {
    context: &'ctx Context<'ctx>,
    keys: Option<DeviceBuffer<'ctx>>,
    values: Option<DeviceBuffer<'ctx>>,
    next_position: Option<u32>,
    failed: bool,
}
fn shape(position: u32) -> Result<(usize, usize)> {
    if position >= crate::MAX_CONTEXT_CELLS as u32 {
        return Err(Error::InvalidQwenShape);
    }
    let next = position as usize + 1;
    let width = next.min(WINDOW);
    Ok((width, (next - width) % WINDOW))
}
fn finite(bytes: &[u8], expected: usize) -> Result<()> {
    if bytes.len() != expected {
        return Err(Error::InvalidQwenShape);
    }
    if bytes.as_chunks::<2>().0.iter().any(|w| u16::from_le_bytes(*w) & 0x7c00 == 0x7c00) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
impl<'ctx> Context<'ctx> {
    /// Explicit caller charge:128MiB, before its weight LRU can grow.
    pub fn mtp_dense_kv_ring(&'ctx self) -> Result<MtpDenseKvRing<'ctx>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.allocated_bytes().checked_add(2 * HALF_RING_BYTES).is_none_or(|n| n > self.budget_bytes()) {
            return Err(Error::BudgetExceeded);
        }
        let keys = self.allocate(HALF_RING_BYTES)?;
        let values = match self.allocate(HALF_RING_BYTES) {
            Ok(v) => v,
            Err(e) => {
                let _ = keys.release();
                return Err(e);
            }
        };
        Ok(MtpDenseKvRing { context: self, keys: Some(keys), values: Some(values), next_position: None, failed: false })
    }
}
impl MtpDenseKvRing<'_> {
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        self.live()
    }
    pub fn allocated_bytes(&self) -> usize {
        2 * HALF_RING_BYTES
    }
    fn live(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() { Err(Error::ContextPoisoned) } else { Ok(()) }
    }
    fn transport(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.failed = true;
            self.next_position = None;
            // The original copy API alone poisons the Context when completion
            // is uncertain. A completed partial mirror refuses reuse while its
            // buffers remain reclaimable under that unchanged cleanup policy.
        }
        result
    }
    /// Full canonical chronological reload after a branch/reset/nonlinear move.
    pub fn reload(&mut self, position: u32, keys: &[u8], values: &[u8]) -> Result<()> {
        self.live()?;
        let (width, start) = shape(position)?;
        finite(keys, width * ROW)?;
        finite(values, width * ROW)?;
        let first = width.min(WINDOW - start) * ROW;
        let result = self.write_window(start, first, [keys, values]);
        self.transport(result)?;
        self.next_position = Some(position + 1);
        Ok(())
    }
    /// Both mirrors of the keys then the values: `first` bytes at `start`, the rest wrapped to the front.
    fn write_window(&mut self, start: usize, first: usize, sources: [&[u8]; 2]) -> Result<()> {
        for (buffer, bytes) in [(self.keys.as_mut(), sources[0]), (self.values.as_mut(), sources[1])] {
            let buffer = buffer.ok_or(Error::ContextPoisoned)?;
            for mirror in [0, WINDOW * ROW] {
                buffer.copy_from_range(mirror + start * ROW, &bytes[..first])?;
                if first < bytes.len() {
                    buffer.copy_from_range(mirror, &bytes[first..])?;
                }
            }
        }
        Ok(())
    }
    /// Only an immediate successor appends, duplicating the two canonical cells.
    pub fn append(&mut self, position: u32, key: &[u8], value: &[u8]) -> Result<()> {
        self.live()?;
        shape(position)?;
        if self.next_position != Some(position) {
            return Err(Error::InvalidQwenShape);
        }
        finite(key, ROW)?;
        finite(value, ROW)?;
        let offset = position as usize % WINDOW * ROW;
        let result = self.write_cells(offset, [key, value]);
        self.transport(result)?;
        self.next_position = Some(position + 1);
        Ok(())
    }
    /// The key and value cell at `offset` in both mirrors.
    fn write_cells(&mut self, offset: usize, sources: [&[u8]; 2]) -> Result<()> {
        for (buffer, bytes) in [(self.keys.as_mut(), sources[0]), (self.values.as_mut(), sources[1])] {
            let buffer = buffer.ok_or(Error::ContextPoisoned)?;
            buffer.copy_from_range(offset, bytes)?;
            buffer.copy_from_range(offset + WINDOW * ROW, bytes)?;
        }
        Ok(())
    }
    /// Opaque ownership selects the active span; no DeviceBuffer is fabricated.
    pub fn attend(&mut self, query: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>, position: u32) -> Result<()> {
        self.live()?;
        let (_, start) = shape(position)?;
        if self.next_position != Some(position + 1) {
            return Err(Error::InvalidQwenShape);
        }
        let kv = crate::MtpDenseKv {
            keys: self.keys.as_ref().ok_or(Error::ContextPoisoned)?,
            values: self.values.as_ref().ok_or(Error::ContextPoisoned)?,
        };
        let window = crate::MtpRingWindow { position, offset: start * ROW };
        let result = self.context.mtp_dense_attend_ring_f16(query, kv, output, window);
        // Prelaunch refusal does not mutate the mirror. Transport/context failures
        // invalidate its numerical reuse along with the actor's failure flag.
        if result.is_err() {
            self.next_position = None;
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        let keys = self.keys.take().map_or(Ok(()), DeviceBuffer::release);
        let values = self.values.take().map_or(Ok(()), DeviceBuffer::release);
        combine(keys, values)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicated_window_chronological_span_boundaries() {
        for p in [0, 1, 63, 64, 32767, 32768, 32769, 65535, 170000, 190000, 262143] {
            let (width, start) = shape(p).unwrap();
            assert!(start + width <= 2 * WINDOW);
            let oldest = p as usize + 1 - width;
            for i in [0, width / 2, width - 1] {
                assert_eq!((start + i) % WINDOW, (oldest + i) % WINDOW);
            }
        }
        assert!(shape(crate::MAX_CONTEXT_CELLS as u32).is_err());
        assert!(shape(crate::TRAINED_CONTEXT_CELLS as u32).is_ok());
        assert!(finite(&[0, 0x7c], 2).is_err());
        assert!(finite(&[0], 2).is_err());
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "mtp_dense_kv_ring_gpu.rs"]
mod gpu_tests;

// Separate literal Original INT8 drafter; the historical F16 owner stays unchanged.
#[path = "mtp_original_int8.rs"]
mod original_int8;
pub use original_int8::MTP_ORIGINAL_WINDOW;
pub(crate) use original_int8::session_assets_sealed;
pub use original_int8::{
    CompletedMtpAttention, CompletedMtpKvReplay, MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalMixed,
    MtpOriginalQuery, OriginalMtpSkipPrior, OriginalMtpSkippedPrefix,
};

pub use original_int8::{
    CompletedDraftKv, CompressedEmbedding, DraftKvFallback, DraftKvOutcome, DraftKvPolicy, DraftKvSources,
    OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, PrefillRows, RecordRun,
};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use original_int8::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpRetainedFullWeights,
    OriginalMtpRetainedPrefix, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    OriginalMtpStepOutput, ScalarDraftKvSources,
};
