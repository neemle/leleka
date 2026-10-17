//! Batched initial staging of an Original prompt chunk (child of `native_prompt_device`, which owns the private
//! command/arena helpers used here). See `OriginalPromptDevice::initialize_staged`.
use super::*;

/// The chunk's initial rows in their cheap form: what `initialize_rows` would assemble on the host, as it is
/// before assembly.
pub struct PromptInputStage<'a, 'ctx> {
    /// The distinct token-embedding rows of the chunk, 2560 little-endian f32 each.
    pub embedding_rows: &'a [u8],
    /// Per chunk row, the index into `embedding_rows` of its embedding.
    pub embedding_index: &'a [u32],
    /// The KAR PLE row cache (64 MiB of 64-byte slots) and the partition books it decodes with.
    pub ple_cache: &'a mut DeviceBuffer<'ctx>,
    pub ple_books: &'a DeviceBuffer<'ctx>,
    /// Cache update records (u32 slot, 50 payload bytes, u16 partition; 56 bytes each) for the rows the cache lacked.
    pub ple_updates: &'a [u8],
    /// Per chunk row, the cache slot of each of its sixteen PLE rows.
    pub ple_slots: &'a [u32],
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// `initialize_rows` without the host assembly of the 10240-float residual rows and the 2560-float PLE rows:
    /// the chunk's distinct embedding rows land in the (still unused) Block span and one kernel broadcasts them to
    /// the four residual streams; the PLE rows are scattered into the KAR cache (cache misses only) and decoded by
    /// one kernel straight into the PleEmbedding span. Same bytes as `initialize_rows`: the broadcast is a copy and
    /// the decode is `leleka_kar_ple_decode`'s arithmetic. A non-finite embedding or PLE value, a bad cache slot
    /// or partition, refuses with the same `NonFiniteMmqOutput` class as the host path.
    pub fn initialize_staged<'arena, 'loan>(
        &mut self,
        mut lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        input: PromptInputStage<'_, 'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "init";
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        let unique = input.embedding_rows.len() / 10240;
        let misses = input.ple_updates.len() / 56;
        let parts = input.ple_books.bytes / 8;
        if t == 0
            || input.embedding_index.len() != t
            || input.ple_slots.len() != t * 16
            || input.embedding_rows.is_empty()
            || !input.embedding_rows.len().is_multiple_of(10240)
            || unique > t
            || !input.ple_updates.len().is_multiple_of(56)
            || misses > t * 16
            || input.ple_cache.bytes != 64 << 20
            || input.ple_books.bytes == 0
            || !input.ple_books.bytes.is_multiple_of(8)
            || parts > 65535
        {
            return Err(Error::InvalidQwenShape);
        }
        if !std::ptr::eq(input.ple_cache.context, self.context)
            || !std::ptr::eq(input.ple_books.context, self.context)
        {
            return Err(Error::ContextMismatch);
        }
        let rh = Self::span(&lease, S::R, 40960)?;
        let eh = Self::span(&lease, S::PleEmbedding, 10240)?;
        let bh = Self::span(&lease, S::Block, 10240)?.checked_subspan(
            t * 10240,
            0,
            unique * 10240,
        )?;
        let cache_h = input.ple_cache.handle.ok_or(Error::ContextPoisoned)?;
        let books_h = input.ple_books.handle.ok_or(Error::ContextPoisoned)?;
        cache_h.validate_projection_extent(64 << 20, 1)?;
        books_h.validate_projection_extent(input.ple_books.bytes, 2)?;
        workspace.reject_alias(cache_h, 64 << 20)?;
        workspace.reject_alias(books_h, input.ple_books.bytes)?;
        // landing area: slot indices | embedding row indices | cache update records
        let cap = self.capacity;
        let slot_bytes = cap * 64;
        let index_bytes = (cap * 4).next_multiple_of(16);
        let total = slot_bytes + index_bytes + cap * 16 * 56;
        if self.stage_scratch.is_none() {
            self.stage_scratch = Some(self.context.allocate(total)?);
        }
        let scratch = self.stage_scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        if scratch.bytes != total {
            return Err(Error::InvalidQwenShape);
        }
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        sh.validate_projection_extent(total, 4)?;
        workspace.reject_alias(sh, total)?;
        let slots_h = sh.checked_subspan(total, 0, t * 64)?;
        let index_h = sh.checked_subspan(total, slot_bytes, t * 4)?;
        let updates_h = if misses > 0 {
            Some(sh.checked_subspan(total, slot_bytes + index_bytes, misses * 56)?)
        } else {
            None
        };
        let flags = self.status()?;
        let mut slot_raw = bytes(t * 64)?;
        for (x, b) in input.ple_slots.iter().zip(slot_raw.as_chunks_mut::<4>().0) {
            b.copy_from_slice(&x.to_le_bytes())
        }
        let mut index_raw = bytes(t * 4)?;
        for (x, b) in input
            .embedding_index
            .iter()
            .zip(index_raw.as_chunks_mut::<4>().0)
        {
            b.copy_from_slice(&x.to_le_bytes())
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(err) => {
                lease.mark_failed();
                workspace.mark_failed();
                self.context.retain_driver();
                return Err(err);
            }
        };
        let api = &self.context.driver.api;
        let mut op = api
            .copy_from(bh, input.embedding_rows)
            .and_then(|()| api.copy_from(slots_h, &slot_raw[..t * 64]))
            .and_then(|()| api.copy_from(index_h, &index_raw));
        if let (Ok(()), Some(h)) = (&op, updates_h) {
            op = api.copy_from(h, input.ple_updates)
        }
        let sync = api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            lease.mark_failed();
            workspace.mark_failed()
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((slot_raw, index_raw));
            self.context.retain_driver()
        }
        combine(combine(op, sync), pop)?;
        let mut v = Vec::new();
        v.try_reserve_exact(4).map_err(|_| Error::HostAllocation)?;
        if let Some(h) = updates_h {
            kernel(
                &mut v,
                3,
                0,
                (misses * 64).div_ceil(256),
                256,
                vec![A::Address(cache_h), A::Address(h), A::U32(misses as u32)],
            );
        }
        kernel(
            &mut v,
            3,
            1,
            (t * 16 * 160).div_ceil(256),
            256,
            vec![
                A::Address(cache_h),
                A::Address(slots_h),
                A::Address(books_h),
                A::Address(eh),
                A::U32(parts as u32),
                A::I64((t * 16) as i64),
                A::Address(flags),
                A::U32(8),
                A::U32(6),
            ],
        );
        kernel(
            &mut v,
            3,
            2,
            (t * 2560).div_ceil(256),
            256,
            vec![
                A::Address(bh),
                A::Address(index_h),
                A::Address(rh),
                A::I64(t as i64),
                A::U32(unique as u32),
                A::Address(flags),
                A::U32(8),
                A::U32(5),
            ],
        );
        scan_gr(&mut v, rh, flags, 10240, t, 7);
        self.run(
            &mut lease,
            workspace,
            v,
            t,
            8,
            &[5, 6, 7],
            &[
                "unused",
                "unused",
                "unused",
                "unused",
                "unused",
                "Original prompt embedding",
                "Original prompt PLE",
                "Original prompt input",
            ],
        )?;
        Ok(OriginalDeviceResidual { lease })
    }
}

#[cfg(test)]
#[path = "prefill_stage_gpu.rs"]
mod gpu_tests;
#[cfg(test)]
#[path = "prefill_stage_gr_gpu.rs"]
mod gr_gpu_tests;
