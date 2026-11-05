//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer.

#[allow(unused_imports)]
use super::*;


impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(in super::super) fn bank(&self) -> Result<&OriginalGroupBank<'ctx>> {
        self.workspace.check()?;
        self.workspace
            .original_group
            .as_ref()
            .ok_or(Error::UnsupportedProjection)
    }
    pub(in super::super) fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        let b = self.bank()?;
        if index != TMP {
            if let Some(arena) = self.arena {
                return arena.span(index);
            }
        }
        let owner = b.buffer(index)?;
        Ok((owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes))
    }
    pub(in super::super) fn handle(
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
    pub(in super::super) fn reject_arena_alias(&self, h: ffi::BufferHandle, bytes: usize) -> Result<()> {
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
    pub(in super::super) fn finite(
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
    pub(in super::super) fn quantize(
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
    pub(in super::super) fn quantize_device_mixed(&self, input: ffi::BufferHandle) -> Result<()> {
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
}
