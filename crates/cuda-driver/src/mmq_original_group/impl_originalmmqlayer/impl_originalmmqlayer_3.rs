//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer (3).

#[allow(unused_imports)]
use super::*;


impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {

    pub(in super::super) fn project(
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
    pub(in super::super) fn width(&self, format: MmqFormat) -> Result<u32> {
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
