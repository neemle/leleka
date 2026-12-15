//! The projection launches of the copy ring (MMQ over the staged group) and the status words they publish: the
//! launch geometry of one projection, and the mapping of the finite and Q8 witness words to the first refusal.

use super::{
    BOUNDS, Error, GroupWidths, IDENTITY, Layout, MmqFormat, OriginalGroupBank, OriginalMmqLayer, ProjectSlots,
    ProjectSpec, Result, TMP, WIDTHS, copy_ring, ffi, format_index, layout,
};

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// Maps the finite/Q8 witness words of every group to the first refusal.
    pub(super) fn check_ring_statuses(flags: &[u8]) -> Result<()> {
        for group in flags.as_chunks::<16>().0.iter() {
            let words = group.as_chunks::<4>().0;
            Self::check_group_status([0, 1, 2, 3].map(|i| u32::from_le_bytes(words[i])))?;
        }
        Ok(())
    }

    fn check_group_status([gu, h, q, down]: [u32; 4]) -> Result<()> {
        Self::check_gate_up_status(gu, h)?;
        Self::check_q8_down_status(q, down)
    }

    fn check_gate_up_status(gu: u32, h: u32) -> Result<()> {
        match gu {
            0 => {}
            1 | 3 => return Err(Error::NonFiniteMmqOutput("Gate")),
            2 => return Err(Error::NonFiniteMmqOutput("Up")),
            _ => return Err(Error::InvalidDriverValue("Original GU finite witness")),
        }
        match h {
            0 => {}
            1 => return Err(Error::NonFiniteMmqOutput("SwiGLU")),
            _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
        Ok(())
    }

    fn check_q8_down_status(q: u32, down: u32) -> Result<()> {
        match q {
            0 => {}
            1 | 3 => return Err(Error::InvalidQ8Activation),
            2 => return Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
            _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
        match down {
            0 => {}
            1 => return Err(Error::NonFiniteMmqOutput("Down")),
            _ => return Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
        Ok(())
    }
    pub(super) fn enqueue_ring_project(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        spec: ProjectSpec,
        slots: ProjectSlots,
    ) -> Result<()> {
        let ProjectSpec { format, down, width } = spec;
        let ProjectSlots { weights, packed, out } = slots;
        let b = self.bank()?;
        let experts = self.staged as u32;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let rows = if down { GroupWidths::active().hidden() } else { GroupWidths::active().gate_up() };
        let tokens = if down { nr } else { self.total };
        let l = layout(format, rows, tokens, width)?;
        let functions = Self::ring_project_functions(b, format, width)?;
        let maxr = self.counts[self.next..self.next + self.staged].iter().copied().max();
        let maxr = maxr.ok_or(Error::InvalidProjectionShape)?;
        let (grid, needs_fix) = self.ring_project_grid(&l, rows, (experts, maxr, width))?;
        let hs = self.ring_project_handles(&l, (weights, packed, out), (down, tokens, experts))?;
        let tmp = self.ring_project_tmp(needs_fix, grid, width)?;
        Self::ring_project_commands(
            ring,
            functions,
            (l, grid),
            (hs, tmp),
            ffi::MmqGroupShape { experts, max_rows: maxr, width },
        )
    }

    /// The projection and fixup function of `format` at tile `width`.
    fn ring_project_functions(
        b: &OriginalGroupBank<'ctx>,
        format: MmqFormat,
        width: u32,
    ) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let fi = format_index(format)?;
        let ti = WIDTHS.iter().position(|j| *j == width).ok_or(Error::UnsupportedProjection)?;
        let f = b.functions[fi][ti].ok_or(Error::UnsupportedProjection)?;
        Ok((f, b.fixups[fi][ti].ok_or(Error::UnsupportedProjection)?))
    }

    /// `(grid, needs fixup)`: complete tiles, or the stream-k grid when the tile count fills the SMs poorly.
    fn ring_project_grid(&self, l: &Layout, rows: u32, (experts, maxr, width): (u32, u32, u32)) -> Result<(u32, bool)> {
        let ntx = maxr.div_ceil(width);
        let tiles =
            (rows / 128).checked_mul(ntx).and_then(|n| n.checked_mul(experts)).ok_or(Error::InvalidProjectionShape)?;
        if tiles.checked_mul(l.columns / l.qk).is_none_or(|n| n >= 1 << 30) {
            return Err(Error::InvalidProjectionShape);
        }
        let sms = self.workspace.experiment.as_ref().ok_or(Error::ContextPoisoned)?.sms;
        let efficiency = 100 * tiles / (sms * tiles.div_ceil(sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { sms };
        Ok((grid, !tiles.is_multiple_of(grid)))
    }

    /// `[weights, packed, output, ids, bounds]` handles of one projection.
    fn ring_project_handles(
        &self,
        l: &Layout,
        (weights, packed, out): (usize, usize, usize),
        (down, tokens, experts): (bool, u32, u32),
    ) -> Result<[ffi::BufferHandle; 5]> {
        let wh = self.handle(weights, 0, l.raw_weight * experts as usize + 4096, 4)?;
        let ph = self.handle(packed, 0, l.packed, 16)?;
        let oh = self.handle(out, 0, l.output, 4)?;
        let ids = self.handle(IDENTITY, 0, tokens as usize * 4, 4)?;
        let offset = if down { self.counts.len() + 1 + (self.next / 16) * 17 } else { self.next };
        let bounds = self.handle(BOUNDS, offset * 4, (experts as usize + 1) * 4, 4)?;
        Ok([wh, ph, oh, ids, bounds])
    }

    /// The stream-k fixup scratch when the grid does not divide the tile count.
    fn ring_project_tmp(&self, needs_fix: bool, grid: u32, width: u32) -> Result<Option<ffi::BufferHandle>> {
        if !needs_fix {
            return Ok(None);
        }
        Ok(Some(self.handle(TMP, 0, grid as usize * width as usize * 128 * 4, 4)?))
    }

    fn ring_project_commands(
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        (f, fix): (ffi::FunctionHandle, ffi::FunctionHandle),
        (l, grid): (Layout, u32),
        ([wh, ph, oh, ids, bounds], tmp): ([ffi::BufferHandle; 5], Option<ffi::BufferHandle>),
        shape: ffi::MmqGroupShape,
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        let routing = ffi::MmqGroupRouting { ids, bounds };
        let buffers = ffi::MmqGroupBuffers { weights: wh, packed: ph, output: oh, tmp };
        ring.enqueue(Command::Project(f, l, grid, ffi::MmqArguments::original_group(buffers, routing, l, shape)))?;
        if let Some(tmp) = tmp {
            let args = ffi::MmqFixupArguments::original_group(routing, oh, tmp, l, shape);
            ring.enqueue(Command::Fixup(fix, grid, args))?;
        }
        Ok(())
    }
}
