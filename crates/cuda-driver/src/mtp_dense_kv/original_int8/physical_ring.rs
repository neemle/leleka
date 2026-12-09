//! Physical storage of the original MTP int8 ring: context validation, ordered close of modules and host mapping,
//! the pool layout and row-range checks, and the Context::mtp_original_int8 entry point; Drop of PhysicalRing.

use super::{
    Context, DeviceBuffer, DraftShape, Error, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, MtpOriginalInt8,
    PhysicalRing, Result, SCRATCH_FLOATS, STATUS_WORDS, combine,
};

impl PhysicalRing<'_> {
    pub(super) fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.unavailable(c)? {
            return Err(Error::ContextPoisoned);
        }
        for (i, b) in self.buffers.iter().enumerate() {
            if let Some(b) = b {
                checked(c, b, self.sizes[i])?;
            } else if !self.selected.as_ref().is_some_and(|s| s.provides(i)) {
                return Err(Error::ContextPoisoned);
            }
        }
        if let Some(s) = &self.selected {
            s.validate(c)?;
        }
        Ok(())
    }
    /// The ring is retired, failed, on a poisoned context, missing a module or without any host mapping.
    fn unavailable(&self, c: &Context<'_>) -> Result<bool> {
        Ok(!self.active.get()
            || self.failed.get()
            || c.is_poisoned()
            || c.handle.is_none()
            || self.modules.iter().any(Option::is_none)
            || (self.selected.is_none() && self.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?.is_none()))
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.active.set(false);
        self.failed.set(true);
        // Same original module -> mapped -> device order and primary arbitration.
        // A poisoned Context retains every actual physical owner and its charge.
        let mut result = self.close_modules(Ok(()));
        result = self.close_mapped(result);
        if let Some(mut s) = self.selected.take() {
            result = combine(result, s.close());
        }
        for b in &mut self.buffers {
            if let Some(buffer) = b.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if close.is_err() {
                    self.context.poison();
                }
                result = combine(result, close);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
    fn close_modules(&mut self, mut result: Result<()>) -> Result<()> {
        for m in &mut self.modules {
            if let Some(module) = m.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(module);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(module.close(), g.finish()),
                        Err(e) => {
                            self.context.poison();
                            std::mem::forget(module);
                            Err(e)
                        }
                    }
                };
                if close.is_err() {
                    self.context.poison();
                }
                result = combine(result, close);
            }
        }
        result
    }
    fn close_mapped(&mut self, result: Result<()>) -> Result<()> {
        let Some(mut mapped) = self.mapped.get_mut().take() else {
            return result;
        };
        let close = if self.context.is_poisoned() {
            std::mem::forget(mapped);
            Err(Error::ContextPoisoned)
        } else {
            match self.context.enter() {
                Ok(g) => {
                    let op = mapped.close();
                    let pop = g.finish();
                    combine(op, pop)
                }
                Err(e) => {
                    self.context.poison();
                    std::mem::forget(mapped);
                    Err(e)
                }
            }
        };
        if close.is_err() {
            self.context.poison();
        }
        combine(result, close)
    }
}
impl Drop for PhysicalRing<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn zero_bytes(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
pub(super) fn checked(c: &Context<'_>, b: &DeviceBuffer<'_>, n: usize) -> Result<u64> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.bytes != n {
        return Err(Error::InvalidQwenShape);
    }
    let h = b.handle.ok_or(Error::ContextPoisoned)?;
    h.validate_projection_extent(n, 4)?;
    Ok(h.qwen_address())
}
pub(super) fn rows_range(first: usize, rows: usize, max_t: usize) -> Result<()> {
    if !(1..=max_t).contains(&rows) || first.checked_add(rows).is_none_or(|e| e > MTP_ORIGINAL_MAX_CELLS) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
/// The device buffers of the ring. The cache cells (2 K/V heads of 256 values) are the same for every served model;
/// the quantized input rows, the per-head words and the attention output follow the model's widths.
pub(super) fn layout(t: usize, shape: &DraftShape) -> Result<(usize, [usize; 15])> {
    if !(1..=8).contains(&t) {
        return Err(Error::InvalidQwenShape);
    }
    let slots = (MTP_ORIGINAL_WINDOW + 4 * t + 64).div_ceil(4);
    Ok((
        slots,
        [
            slots * 2048,
            slots * 2048,
            slots * 64,
            slots * 64,
            65536 * 4,
            t * (shape.n + shape.n / 32 * 4),
            t * 2048,
            t * 2048,
            t * shape.heads * 4,
            t * 4 * 4,
            STATUS_WORDS * 4,
            shape.attention_width() * 4,
            SCRATCH_FLOATS * 4,
            MTP_ORIGINAL_WINDOW * 4,
            16,
        ],
    ))
}
impl Context<'_> {
    pub fn mtp_original_int8(&self, max_t: usize) -> Result<MtpOriginalInt8<'_>> {
        MtpOriginalInt8::new(self, max_t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The buffers the ring had for Flash-Next before they followed the shape.
    #[test]
    fn flash_next_ring_buffers_keep_their_literals() {
        let t = 8;
        let (slots, sizes) = layout(t, &DraftShape::FLASH_NEXT).unwrap();
        assert_eq!(slots, (MTP_ORIGINAL_WINDOW + 4 * t + 64).div_ceil(4));
        assert_eq!(sizes[5], t * 2880);
        assert_eq!(sizes[8], t * 24 * 4);
        assert_eq!(sizes[11], 6144 * 4);
        assert_eq!(sizes[6], t * 2048);
    }

    /// Qwen4 has 16 query heads of 256 and a 2048-wide stream; its K/V cells are the same 2 by 256.
    #[test]
    fn qwen4_ring_buffers_follow_the_model_widths() {
        let t = 8;
        let (flash_slots, flash) = layout(t, &DraftShape::FLASH_NEXT).unwrap();
        let (slots, sizes) = layout(t, &DraftShape::QWEN4_35B).unwrap();
        assert_eq!(slots, flash_slots);
        assert_eq!(sizes[5], t * (2048 + 2048 / 32 * 4));
        assert_eq!(sizes[8], t * 16 * 4);
        assert_eq!(sizes[11], 4096 * 4);
        for same in [0, 1, 2, 3, 4, 6, 7, 9, 10, 12, 13, 14] {
            assert_eq!(sizes[same], flash[same], "buffer {same} does not depend on the model");
        }
    }

    /// The chunk scratch keeps its 24-head upper bound, so it holds the partials of both models' heads.
    #[test]
    fn the_chunk_scratch_holds_the_heads_of_every_model() {
        for shape in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
            let (_, sizes) = layout(8, &shape).unwrap();
            assert!(sizes[12] >= CHUNKS_FOR_TEST * shape.heads * (shape.head_dim + 2) * 4, "{shape:?}");
        }
    }
    const CHUNKS_FOR_TEST: usize = 512;
}
