//! OriginalMmqLayer buffer access and safety checks: bank spans and handles, arena alias refusal, the finite-scan
//! status decoding, the activation quantizer lookup, and staging of one expert with source overlap proofs.

use crate::mmq::resident::original_group::GroupWidths;

use super::{
    D, DeviceBuffer, Error, FORMATS, FiniteScan, H, MmqFormat, OriginalGroupBank, OriginalMmqLayer, QuantizeSlots,
    QueuedCommand, ROW_IDS, Result, STATUS, TMP, WD, WG, XQ, commands, ffi, layout,
};

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(in super::super) fn bank(&self) -> Result<&OriginalGroupBank<'ctx>> {
        self.workspace.check()?;
        self.workspace.original_group.as_ref().ok_or(Error::UnsupportedProjection)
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
            let w = GroupWidths::active();
            (self.bounds[self.next] as usize)
                .checked_mul(if index == H { w.ff_bytes(1) } else { w.hidden_bytes(1) })
                .ok_or(Error::InvalidProjectionShape)?
        } else {
            0
        };
        let h = h.checked_subspan(n, group.checked_add(offset).ok_or(Error::InvalidProjectionShape)?, bytes)?;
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
    pub(in super::super) fn finite(&self, commands: Vec<QueuedCommand>, scan: FiniteScan) -> Result<()> {
        let FiniteScan { source, amount, q8, label } = scan;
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
            ffi::MmqResidentArguments::finite(source, status, u32::from(q8), amount as u32, tail as u32),
        ));
        Self::finite_status(w.run_queued(cmds, Some(status))?, q8, label)
    }
    /// The refusal named by the finite-scan status word (`0` is clean).
    fn finite_status(flags: u32, q8: bool, label: &'static str) -> Result<()> {
        match flags {
            0 => Ok(()),
            1 | 3 if q8 => Err(Error::InvalidQ8Activation),
            2 if q8 => Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
            1 => Err(Error::NonFiniteMmqOutput(label)),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
    pub(in super::super) fn quantize(&self, slots: QuantizeSlots, tokens: u32, columns: u32) -> Result<()> {
        let QuantizeSlots { input, packed, ids } = slots;
        let b = self.bank()?;
        let (f, rows) = Self::quantize_format(columns);
        let l = layout(f, rows, tokens, 64)?;
        let capacity_bytes = GroupWidths::active().hidden_bytes(b.capacity as usize);
        let ih = self.handle(input, 0, if ids.is_some() { capacity_bytes } else { l.input }, 16)?;
        let qh = self.handle(packed, 0, l.packed, 16)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalHelper(
            self.workspace.kernel(0)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(qh, (l.packed / 4) as u32),
        ));
        let id_handle = ids.map(|i| self.handle(i, 0, tokens as usize * 4, 4)).transpose()?;
        let args = ffi::MmqQuantArguments::original_indexed(ih, id_handle, qh, l);
        cmds.push(QueuedCommand::Quantize(self.quantizer()?, l, args));
        self.finite(cmds, FiniteScan { source: qh, amount: l.payload / 144, q8: true, label: "Q8" })
    }
    /// The format and row count whose Q8 layout holds activations of `columns`.
    fn quantize_format(columns: u32) -> (MmqFormat, u32) {
        let w = GroupWidths::active();
        if columns == w.hidden() { (MmqFormat::Iq3XxsGateUp, w.gate_up()) } else { (MmqFormat::Iq4NlDown, w.hidden()) }
    }
    pub(crate) fn quantizer(&self) -> Result<ffi::FunctionHandle> {
        self.workspace.experiment.as_ref().ok_or(Error::ContextPoisoned)?.quantizer.ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn quantize_device_mixed(&self, input: ffi::BufferHandle) -> Result<()> {
        let b = self.bank()?;
        let l = layout(MmqFormat::Iq3XxsGateUp, GroupWidths::active().gate_up(), self.total, 64)?;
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
        self.finite(cmds, FiniteScan { source: qh, amount: l.payload / 144, q8: true, label: "Q8" })
    }
    pub fn stage_expert(&mut self, formats: [MmqFormat; 3], raw: [&DeviceBuffer<'_>; 3]) -> Result<()> {
        self.check_stage_request(formats)?;
        let b = self.bank()?;
        let gu = formats[0].layout(1)?;
        let down = formats[2].layout(1)?;
        let amounts = (gu.raw_weight, down.raw_weight);
        self.handle(WG, self.staged * gu.raw_weight * 2, gu.raw_weight * 2, 4)?;
        self.handle(WD, self.staged * down.raw_weight, down.raw_weight, 4)?;
        let raw = [
            self.stage_source(b, 0, (raw, formats), amounts)?,
            self.stage_source(b, 1, (raw, formats), amounts)?,
            self.stage_source(b, 2, (raw, formats), amounts)?,
        ];
        self.stage_raw(formats, raw)
    }
    /// The staging group has room and the formats are the admitted gate/up pair and down format of this group.
    pub(in super::super) fn check_stage_request(&self, formats: [MmqFormat; 3]) -> Result<()> {
        let n = (self.counts.len() - self.next).min(16);
        if self.completed || self.staged >= n {
            return Err(Error::InvalidProjectionShape);
        }
        if formats[0] != formats[1]
            || formats[0].is_down()
            || !formats[2].is_down()
            || self.formats.is_some_and(|f| f != formats)
        {
            return Err(Error::UnsupportedProjection);
        }
        Ok(())
    }
    /// The device handle of source `i`, once its size, owner and alignment and its non-overlap are proven.
    fn stage_source(
        &self,
        b: &OriginalGroupBank<'ctx>,
        i: usize,
        (raw, formats): ([&DeviceBuffer<'_>; 3], [MmqFormat; 3]),
        (gu_raw, down_raw): (usize, usize),
    ) -> Result<ffi::BufferHandle> {
        let source = raw[i];
        let expected = if i < 2 { gu_raw } else { down_raw };
        let alignment = if formats[i] == MmqFormat::Iq4XsGateUp { 4 } else { 2 };
        if source.bytes != expected {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(b.context, source.context) {
            return Err(Error::ContextMismatch);
        }
        let h = source.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(expected, alignment)?;
        self.reject_source_overlaps(b, (i, h, expected), raw)?;
        Ok(h)
    }
    fn reject_source_overlaps(
        &self,
        b: &OriginalGroupBank<'ctx>,
        (i, h, expected): (usize, ffi::BufferHandle, usize),
        raw: [&DeviceBuffer<'_>; 3],
    ) -> Result<()> {
        for prior in raw.iter().take(i) {
            if h.overlaps(expected, prior.handle.ok_or(Error::ContextPoisoned)?, prior.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for owner in b.buffers.iter().chain(self.workspace.buffers.iter()).flatten() {
            if h.overlaps(expected, owner.handle.ok_or(Error::ContextPoisoned)?, owner.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.reject_arena_alias(h, expected)
    }
}
