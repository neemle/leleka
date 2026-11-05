//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer.

#[allow(unused_imports)]
use super::*;

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(super) fn bank(&self) -> Result<&OriginalGroupBank<'ctx>> {
        self.workspace.check()?;
        self.workspace
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)
    }
    pub(super) fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        let b = self.bank()?;
        if index != TMP {
            if let Some(arena) = self.arena {
                return arena.span(index);
            }
        }
        let owner = b.buffer(index)?;
        Ok((owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes))
    }
    pub(super) fn handle(
        &self,
        index: usize,
        offset: usize,
        bytes: usize,
        align: u64,
    ) -> Result<ffi::BufferHandle> {
        let (h, n) = self.span(index)?;
        let group = if self.arena.is_some() && matches!(index, H | D) {
            (self.bounds[self.next] as usize)
                .checked_mul(if index == H { 640 * 4 } else { 2560 * 4 })
                .ok_or(Error::InvalidProjectionShape)?
        } else {
            0
        };
        let h = h.checked_subspan(
            n,
            group
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
            bytes,
        )?;
        h.validate_projection_extent(bytes, align)?;
        Ok(h)
    }
    pub(super) fn reject_arena_alias(&self, h: ffi::BufferHandle, bytes: usize) -> Result<()> {
        if let Some(arena) = self.arena {
            for index in 0..TMP {
                let (a, n) = arena.span(index)?;
                if h.overlaps(bytes, a, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub(super) fn finite(
        &self,
        commands: Vec<QueuedCommand>,
        source: ffi::BufferHandle,
        amount: usize,
        q8: bool,
        label: &'static str,
    ) -> Result<()> {
        let w = &*self.workspace;
        let status = w.handle(STATUS, 4, 4)?;
        let tail = if q8 { 128 * 144 } else { 0 };
        let mut cmds = commands;
        if cmds.len() > 3 {
            return Err(Error::InvalidProjectionShape);
        }
        cmds.push(w.zero_command(STATUS, 4)?);
        cmds.push(QueuedCommand::OriginalHelper(
            w.kernel(1)?,
            ((if q8 { amount * 144 + tail } else { amount * 4 }) / 4) as u32,
            ffi::MmqResidentArguments::finite(
                source,
                status,
                u32::from(q8),
                amount as u32,
                tail as u32,
            ),
        ));
        match w.run_queued(cmds, Some(status))? {
            0 => Ok(()),
            1 | 3 if q8 => Err(Error::InvalidQ8Activation),
            2 if q8 => Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
            1 => Err(Error::NonFiniteMmqOutput(label)),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
    pub(super) fn quantize(
        &self,
        input: usize,
        packed: usize,
        tokens: u32,
        columns: u32,
        ids: Option<usize>,
    ) -> Result<()> {
        let b = self.bank()?;
        let f = if columns == 2560 {
            MmqFormat::Iq3XxsGateUp
        } else {
            MmqFormat::Iq4NlDown
        };
        let l = layout(f, if columns == 2560 { 1280 } else { 2560 }, tokens, 64)?;
        let ih = self.handle(
            input,
            0,
            if ids.is_some() {
                b.capacity as usize * 10240
            } else {
                l.input
            },
            16,
        )?;
        let qh = self.handle(packed, 0, l.packed, 16)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalHelper(
            self.workspace.kernel(0)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(qh, (l.packed / 4) as u32),
        ));
        let id_handle = ids
            .map(|i| self.handle(i, 0, tokens as usize * 4, 4))
            .transpose()?;
        let args = ffi::MmqQuantArguments::original_indexed(ih, id_handle, qh, l);
        cmds.push(QueuedCommand::Quantize(
            self.workspace
                .experiment
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .quantizer
                .ok_or(Error::ContextPoisoned)?,
            l,
            args,
        ));
        self.finite(cmds, qh, l.payload / 144, true, "Q8")
    }
    pub(super) fn quantize_device_mixed(&self, input: ffi::BufferHandle) -> Result<()> {
        let b = self.bank()?;
        let l = layout(MmqFormat::Iq3XxsGateUp, 1280, self.total, 64)?;
        let qh = self.handle(XQ, 0, l.packed, 16)?;
        let ids = self.handle(ROW_IDS, 0, self.total as usize * 4, 4)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalHelper(
            self.workspace.kernel(0)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(qh, (l.packed / 4) as u32),
        ));
        cmds.push(QueuedCommand::Quantize(
            self.workspace
                .experiment
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .quantizer
                .ok_or(Error::ContextPoisoned)?,
            l,
            ffi::MmqQuantArguments::original_indexed(input, Some(ids), qh, l),
        ));
        self.finite(cmds, qh, l.payload / 144, true, "Q8")
    }
    pub fn stage_expert(
        &mut self,
        formats: [MmqFormat; 3],
        raw: [&DeviceBuffer<'_>; 3],
    ) -> Result<()> {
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
        let mut handles = [None; 3];
        for (i, source) in raw.into_iter().enumerate() {
            let expected = if i < 2 {
                gu.raw_weight
            } else {
                down.raw_weight
            };
            let alignment = if formats[i] == MmqFormat::Iq4XsGateUp {
                4
            } else {
                2
            };
            if source.bytes != expected {
                return Err(Error::InvalidProjectionShape);
            }
            if !std::ptr::eq(b.context, source.context) {
                return Err(Error::ContextMismatch);
            }
            let h = source.handle.ok_or(Error::ContextPoisoned)?;
            h.validate_projection_extent(expected, alignment)?;
            for prior in raw.iter().take(i) {
                if h.overlaps(
                    expected,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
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
                    expected,
                    owner.handle.ok_or(Error::ContextPoisoned)?,
                    owner.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            self.reject_arena_alias(h, expected)?;
            handles[i] = Some(h);
        }
        let raw = [
            handles[0].ok_or(Error::ContextPoisoned)?,
            handles[1].ok_or(Error::ContextPoisoned)?,
            handles[2].ok_or(Error::ContextPoisoned)?,
        ];
        self.stage_raw(formats, raw)
    }

    pub(super) fn stage_raw(&mut self, formats: [MmqFormat; 3], raw: [ffi::BufferHandle; 3]) -> Result<()> {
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

    pub(super) fn project(
        &self,
        format: MmqFormat,
        weights: usize,
        packed: usize,
        out: usize,
        down: bool,
        width: u32,
    ) -> Result<()> {
        let b = self.bank()?;
        let experts = self.staged as u32;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let rows = if down { 2560 } else { 1280 };
        let tokens = if down { nr } else { self.total };
        let l = layout(format, rows, tokens, width)?;
        let fi = format_index(format)?;
        let ti = WIDTHS
            .iter()
            .position(|j| *j == width)
            .ok_or(Error::UnsupportedProjection)?;
        let f = b.functions[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let fix = b.fixups[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let ntx = maxr.div_ceil(width);
        let tiles = (rows / 128)
            .checked_mul(ntx)
            .and_then(|n| n.checked_mul(experts))
            .ok_or(Error::InvalidProjectionShape)?;
        if tiles
            .checked_mul(l.columns / l.qk)
            .is_none_or(|n| n >= 1 << 30)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let sms = self
            .workspace
            .experiment
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .sms;
        let efficiency = 100 * tiles / (sms * tiles.div_ceil(sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { sms };
        let needs_fix = !tiles.is_multiple_of(grid);
        let wh = self.handle(weights, 0, l.raw_weight * experts as usize + 4096, 4)?;
        let ph = self.handle(packed, 0, l.packed, 16)?;
        let oh = self.handle(out, 0, l.output, 4)?;
        let ids = self.handle(IDENTITY, 0, tokens as usize * 4, 4)?;
        let offset = if down {
            self.counts.len() + 1 + (self.next / 16) * 17
        } else {
            self.next
        };
        let bounds = self.handle(BOUNDS, offset * 4, (experts as usize + 1) * 4, 4)?;
        let tmp = if needs_fix {
            Some(self.handle(TMP, 0, grid as usize * width as usize * 128 * 4, 4)?)
        } else {
            None
        };
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::original_group(
                wh, ph, ids, bounds, oh, tmp, l, experts, maxr, width,
            ),
        ));
        if let Some(tmp) = tmp {
            cmds.push(QueuedCommand::Fixup(
                fix,
                grid,
                ffi::MmqFixupArguments::original_group(
                    ids, bounds, oh, tmp, l, experts, maxr, width,
                ),
            ));
        }
        let source = if down {
            oh
        } else {
            self.handle(
                out,
                self.bounds[self.next] as usize * 1280 * 4,
                nr as usize * 1280 * 4,
                4,
            )?
        };
        if down {
            self.finite(cmds, source, nr as usize * 2560, false, "Down")
        } else {
            // Same complete exponent scan with separate role bits. Gate outranks Up
            // after the one successful GU/fixup drain, without introducing a D2H failure
            // during numerical arbitration. All nr*1280 real words are inspected.
            let status = self.workspace.handle(STATUS, 4, 4)?;
            cmds.push(self.workspace.zero_command(STATUS, 4)?);
            cmds.push(QueuedCommand::OriginalHelper(
                b.gu_finite.ok_or(Error::ContextPoisoned)?,
                nr * 1280,
                ffi::MmqResidentArguments::finite(source, status, 0, nr * 1280, 0),
            ));
            match self.workspace.run_queued(cmds, Some(status))? {
                0 => Ok(()),
                1 | 3 => Err(Error::NonFiniteMmqOutput("Gate")),
                2 => Err(Error::NonFiniteMmqOutput("Up")),
                _ => Err(Error::InvalidDriverValue("Original GU finite witness")),
            }
        }
    }
    pub(super) fn width(&self, format: MmqFormat) -> Result<u32> {
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let i = format_index(format)?;
        let b = self.bank()?;
        let mut best = None;
        let mut tiles = u32::MAX;
        for (j, width) in WIDTHS.into_iter().enumerate() {
            if tiles <= 1 {
                break;
            }
            if b.functions[i][j].is_none() {
                continue;
            }
            let n = maxr.div_ceil(width);
            if n < tiles {
                best = Some(width);
                tiles = n;
            }
        }
        best.ok_or(Error::UnsupportedProjection)
    }
    pub fn run_group<'a>(&'a mut self) -> Result<OriginalMmqOutput<'a, 'layer, 'ctx>> {
        if self.completed
            || self.staged == 0
            || self.staged != (self.counts.len() - self.next).min(16)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let formats = self.formats.ok_or(Error::InvalidProjectionShape)?;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let b = self.bank()?;
        let mut zeros = commands()?;
        for (index, bytes) in [
            (WG, formats[0].layout(1)?.raw_weight * 2 * self.staged),
            (WD, formats[2].layout(1)?.raw_weight * self.staged),
        ] {
            let h = self.handle(index, bytes, 4096, 4)?;
            zeros.push(QueuedCommand::OriginalHelper(
                self.workspace.kernel(0)?,
                1024,
                ffi::MmqResidentArguments::zero(h, 1024),
            ));
        }
        self.workspace.run_queued(zeros, None)?;
        self.project(formats[0], WG, XQ, GU, false, self.width(formats[0])?)?;
        let b = self.bank()?;
        let gu = self.handle(
            GU,
            self.bounds[self.next] as usize * 1280 * 4,
            nr as usize * 1280 * 4,
            4,
        )?;
        let h = self.handle(H, 0, nr as usize * 640 * 4, 4)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalSwiglu(
            b.swiglu.ok_or(Error::ContextPoisoned)?,
            nr,
            ffi::MmqOriginalSwigluArguments::new(gu, h, nr),
        ));
        self.finite(cmds, h, nr as usize * 640, false, "SwiGLU")?;
        self.quantize(H, HQ, nr, 640, None)?;
        self.project(formats[2], WD, HQ, D, true, self.width(formats[2])?)?;
        self.completed = true;
        Ok(OriginalMmqOutput { layer: self })
    }
    pub fn finish_group(&mut self) -> Result<()> {
        if !self.completed
            || self.staged != (self.counts.len() - self.next).min(16)
            || self.staged == 0
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Called only after the affine output loan drops. Numerical outputs cannot
        // survive the next staged group through an external ready handle.
        self.next += self.staged;
        self.staged = 0;
        self.formats = None;
        self.completed = false;
        Ok(())
    }
    pub fn finish(self) -> Result<()> {
        if self.next != self.counts.len() || self.staged != 0 {
            Err(Error::InvalidProjectionShape)
        } else {
            Ok(())
        }
    }
}
