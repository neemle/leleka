//! Expert staging into OriginalMmqLayer: picks the next gate/up and down slots, proves raw sources disjoint, and
//! stages an expert from retained registered slices or from a completed prompt-cache prefix.

use super::{
    Error, MmqFormat, OriginalGroupBank, OriginalMmqLayer, QueuedCommand, Result, WD, WG, commands, ffi, kind,
};

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(in super::super) fn stage_raw(&mut self, formats: [MmqFormat; 3], raw: [ffi::BufferHandle; 3]) -> Result<()> {
        self.check_stage_request(formats)?;
        let b = self.bank()?;
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let (wh, dh) = self.stage_slots(b, raw, (gu.raw_weight, down.raw_weight))?;
        let mut commands = commands()?;
        commands.push(QueuedCommand::OriginalGather(
            b.gather.ok_or(Error::ContextPoisoned)?,
            ((gu.raw_weight * 2 + down.raw_weight) / 16) as u32,
            ffi::MmqOriginalGatherArguments::new(raw, wh, dh, gu.raw_weight, down.raw_weight),
        ));
        self.workspace.run_queued(commands, None)?;
        self.formats = Some(formats);
        self.staged += 1;
        Ok(())
    }
    /// The gate/up and down slots of the next staged expert, once the raw sources are proven disjoint from every owner.
    fn stage_slots(
        &self,
        b: &OriginalGroupBank<'ctx>,
        raw: [ffi::BufferHandle; 3],
        (gu_raw, down_raw): (usize, usize),
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let wh = self.handle(WG, self.staged * gu_raw * 2, gu_raw * 2, 4)?;
        let dh = self.handle(WD, self.staged * down_raw, down_raw, 4)?;
        self.check_raw_handles(b, raw, (gu_raw, down_raw))?;
        for (i, h) in raw.iter().enumerate() {
            self.reject_arena_alias(*h, Self::raw_amount(i, (gu_raw, down_raw)))?;
        }
        // All admitted formats have real 16-byte-aligned lengths/owners. This is
        // exactly Original gather_native's copy16 branch, not three host-staged copies.
        wh.validate_projection_extent(gu_raw * 2, 16)?;
        dh.validate_projection_extent(down_raw, 16)?;
        for (h, bytes) in [(raw[0], gu_raw), (raw[1], gu_raw), (raw[2], down_raw)] {
            h.validate_projection_extent(bytes, 16)?;
        }
        Ok((wh, dh))
    }
    fn raw_amount(i: usize, (gu_raw, down_raw): (usize, usize)) -> usize {
        if i < 2 { gu_raw } else { down_raw }
    }
    fn check_raw_handles(
        &self,
        b: &OriginalGroupBank<'ctx>,
        raw: [ffi::BufferHandle; 3],
        amounts: (usize, usize),
    ) -> Result<()> {
        for (i, h) in raw.iter().enumerate() {
            let amount = Self::raw_amount(i, amounts);
            h.validate_projection_extent(amount, 16)?;
            for (j, prior) in raw.iter().take(i).enumerate() {
                if h.overlaps(amount, *prior, Self::raw_amount(j, amounts)) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b.buffers.iter().chain(self.workspace.buffers.iter()).flatten() {
                if h.overlaps(amount, owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    /// Gather actual registered immutable source slices. No raw address or
    /// fabricated DeviceBuffer can be supplied by the runtime caller.
    pub fn stage_expert_retained(
        &mut self,
        formats: [MmqFormat; 3],
        bank: &crate::MappedExpertBank<'ctx>,
        spans: &[leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        if !bank.cache_context_matches(self.workspace.context) || !bank.eligible(spans) {
            return Err(Error::ContextMismatch);
        }
        Self::check_retained_spans(formats, spans)?;
        let handles = [
            bank.retained_span_handle(&spans[0])?,
            bank.retained_span_handle(&spans[1])?,
            bank.retained_span_handle(&spans[2])?,
        ];
        // stage_raw performs an actual full gather drain before releasing this bank borrow.
        self.stage_raw(formats, handles)
    }
    /// Each span has the kind and exact raw weight length of its format (gate and up share the gate-up layout).
    fn check_retained_spans(
        formats: [MmqFormat; 3],
        spans: &[leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        for (i, span) in spans.iter().enumerate() {
            if span.raw_kind() != kind(formats[i])
                || span.bytes().len() != if i < 2 { gu.raw_weight } else { down.raw_weight }
            {
                return Err(Error::InvalidProjectionShape);
            }
        }
        Ok(())
    }
    /// Only a completed real cache prefix inside this affine prompt arena is
    /// eligible. Lent/scratch bytes remain misses; the cache owner cannot refill
    /// them while the prompt rows hold its allocation's mutable tail loan.
    pub fn stage_expert_from_prompt_cache(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        expert: usize,
        formats: [MmqFormat; 3],
    ) -> Result<bool> {
        if !read.context_matches(self.workspace.context) {
            return Err(Error::ContextMismatch);
        }
        let Some((blob, extent)) = read.lease().cache_expert_span(layer, expert)? else {
            return Ok(false);
        };
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let amount = gu
            .raw_weight
            .checked_mul(2)
            .and_then(|n| n.checked_add(down.raw_weight))
            .ok_or(Error::InvalidProjectionShape)?;
        if amount > extent {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = Self::cache_expert_handles(blob, extent, (gu.raw_weight, down.raw_weight))?;
        self.stage_raw(formats, handles)?;
        Ok(true)
    }
    /// The gate, up and down slices of one cached expert blob.
    fn cache_expert_handles(
        blob: ffi::BufferHandle,
        extent: usize,
        (gu_raw, down_raw): (usize, usize),
    ) -> Result<[ffi::BufferHandle; 3]> {
        Ok([
            blob.checked_subspan(extent, 0, gu_raw)?,
            blob.checked_subspan(extent, gu_raw, gu_raw)?,
            blob.checked_subspan(extent, gu_raw * 2, down_raw)?,
        ])
    }
}
