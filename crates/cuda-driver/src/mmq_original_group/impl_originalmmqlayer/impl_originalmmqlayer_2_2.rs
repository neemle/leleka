//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer (2).

#[allow(unused_imports)]
use super::*;


impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {

    pub(in super::super) fn stage_raw(&mut self, formats: [MmqFormat; 3], raw: [ffi::BufferHandle; 3]) -> Result<()> {
        let n = (self.counts.len() - self.next).min(16);
        if self.completed || self.staged >= n {
            return Err(Error::InvalidProjectionShape);
        }
        if formats[0] != formats[1]
            || !FORMATS[..5].contains(&formats[0])
            || !FORMATS[5..].contains(&formats[2])
            || self.formats.is_some_and(|f| f != formats)
        {
            return Err(Error::UnsupportedProjection);
        }
        let b = self.bank()?;
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let wh = self.handle(WG, self.staged * gu.raw_weight * 2, gu.raw_weight * 2, 4)?;
        let dh = self.handle(WD, self.staged * down.raw_weight, down.raw_weight, 4)?;
        for (i, h) in raw.iter().enumerate() {
            let amount = if i < 2 {
                gu.raw_weight
            } else {
                down.raw_weight
            };
            h.validate_projection_extent(amount, 16)?;
            for (j, prior) in raw.iter().take(i).enumerate() {
                let prior_amount = if j < 2 {
                    gu.raw_weight
                } else {
                    down.raw_weight
                };
                if h.overlaps(amount, *prior, prior_amount) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for owner in b
                .buffers
                .iter()
                .chain(self.workspace.buffers.iter())
                .flatten()
            {
                if h.overlaps(
                    amount,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for (i, h) in raw.iter().enumerate() {
            self.reject_arena_alias(
                *h,
                if i < 2 {
                    gu.raw_weight
                } else {
                    down.raw_weight
                },
            )?;
        }
        // All admitted formats have real 16-byte-aligned lengths/owners. This is
        // exactly Original gather_native's copy16 branch, not three host-staged copies.
        wh.validate_projection_extent(gu.raw_weight * 2, 16)?;
        dh.validate_projection_extent(down.raw_weight, 16)?;
        for (h, bytes) in [
            (raw[0], gu.raw_weight),
            (raw[1], gu.raw_weight),
            (raw[2], down.raw_weight),
        ] {
            h.validate_projection_extent(bytes, 16)?;
        }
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
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        for (i, span) in spans.iter().enumerate() {
            if span.raw_kind() != kind(formats[i])
                || span.bytes().len()
                    != if i < 2 {
                        gu.raw_weight
                    } else {
                        down.raw_weight
                    }
            {
                return Err(Error::InvalidProjectionShape);
            }
        }
        let handles = [
            bank.retained_span_handle(&spans[0])?,
            bank.retained_span_handle(&spans[1])?,
            bank.retained_span_handle(&spans[2])?,
        ];
        // stage_raw performs an actual full gather drain before releasing this bank borrow.
        self.stage_raw(formats, handles)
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
        self.stage_raw(
            formats,
            [
                blob.checked_subspan(extent, 0, gu.raw_weight)?,
                blob.checked_subspan(extent, gu.raw_weight, gu.raw_weight)?,
                blob.checked_subspan(extent, gu.raw_weight * 2, down.raw_weight)?,
            ],
        )?;
        Ok(true)
    }
}
