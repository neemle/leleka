//! Grouped projection of OriginalMmqLayer: plans the gate/up and down launches (kernels, stream-k grid, fixup),
//! builds their arguments, runs the group (projection, SwiGLU, hidden quantize) and arbitrates finite status.

use crate::mmq::resident::original_group::GroupWidths;

use super::{
    BOUNDS, D, Error, FiniteScan, GU, H, HQ, IDENTITY, Layout, MmqFormat, OriginalGroupBank, OriginalMmqLayer,
    OriginalMmqOutput, ProjectSlots, ProjectSpec, QuantizeSlots, QueuedCommand, Result, STATUS, TMP, WD, WG, WIDTHS,
    XQ, commands, ffi, format_index, layout,
};

/// What `project` decided before touching any buffer.
pub(crate) struct ProjectPlan {
    pub(crate) layout: Layout,
    pub(crate) function: ffi::FunctionHandle,
    pub(crate) fixup: ffi::FunctionHandle,
    pub(crate) experts: u32,
    pub(crate) nr: u32,
    pub(crate) tokens: u32,
    pub(crate) maxr: u32,
    pub(crate) grid: u32,
    pub(crate) needs_fix: bool,
}

/// The device handles one projection reads and writes.
pub(crate) struct ProjectHandles {
    pub(crate) weights: ffi::BufferHandle,
    pub(crate) packed: ffi::BufferHandle,
    pub(crate) out: ffi::BufferHandle,
    pub(crate) ids: ffi::BufferHandle,
    pub(crate) bounds: ffi::BufferHandle,
    pub(crate) tmp: Option<ffi::BufferHandle>,
}

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(in super::super) fn project(&self, spec: ProjectSpec, slots: ProjectSlots) -> Result<()> {
        let ProjectSpec { format, down, width } = spec;
        let ProjectSlots { weights, packed, out } = slots;
        let b = self.bank()?;
        let plan = self.project_plan(b, format, down, width)?;
        let h = self.project_handles(&plan, (weights, packed, out), (down, width))?;
        let cmds = Self::project_commands(&plan, &h, width)?;
        if down {
            let amount = GroupWidths::active().hidden() as usize * plan.nr as usize;
            let scan = FiniteScan { source: h.out, amount, q8: false, label: "Down" };
            return self.finite(cmds, scan);
        }
        let w = GroupWidths::active();
        let (start, count) = (self.bounds[self.next] as usize, plan.nr as usize);
        let source = self.handle(out, w.gate_up_bytes(start), w.gate_up_bytes(count), 4)?;
        self.finish_gate_up(b, cmds, source, plan.nr)
    }
    pub(crate) fn project_plan(
        &self,
        b: &OriginalGroupBank<'ctx>,
        format: MmqFormat,
        down: bool,
        width: u32,
    ) -> Result<ProjectPlan> {
        let experts = self.staged as u32;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let rows = if down { GroupWidths::active().hidden() } else { GroupWidths::active().gate_up() };
        let tokens = if down { nr } else { self.total };
        let layout = layout(format, rows, tokens, width)?;
        let (function, fixup) = Self::project_kernels(b, format, width)?;
        let maxr = self.counts[self.next..self.next + self.staged]
            .iter()
            .copied()
            .max()
            .ok_or(Error::InvalidProjectionShape)?;
        let (grid, needs_fix) = self.project_grid(&layout, (rows, experts), (maxr, width))?;
        Ok(ProjectPlan { layout, function, fixup, experts, nr, tokens, maxr, grid, needs_fix })
    }
    /// The projection and fixup kernels of a format at a tile width.
    fn project_kernels(
        b: &OriginalGroupBank<'ctx>,
        format: MmqFormat,
        width: u32,
    ) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let fi = format_index(format)?;
        let ti = WIDTHS.iter().position(|j| *j == width).ok_or(Error::UnsupportedProjection)?;
        let f = b.functions[fi][ti].ok_or(Error::UnsupportedProjection)?;
        let fix = b.fixups[fi][ti].ok_or(Error::UnsupportedProjection)?;
        Ok((f, fix))
    }
    /// The launch grid and whether the stream-k fixup kernel is needed.
    fn project_grid(&self, l: &Layout, (rows, experts): (u32, u32), (maxr, width): (u32, u32)) -> Result<(u32, bool)> {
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
    pub(crate) fn project_handles(
        &self,
        plan: &ProjectPlan,
        (weights, packed, out): (usize, usize, usize),
        (down, width): (bool, u32),
    ) -> Result<ProjectHandles> {
        let (l, experts) = (&plan.layout, plan.experts);
        let wh = self.handle(weights, 0, l.raw_weight * experts as usize + 4096, 4)?;
        let ph = self.handle(packed, 0, l.packed, 16)?;
        let oh = self.handle(out, 0, l.output, 4)?;
        let ids = self.handle(IDENTITY, 0, plan.tokens as usize * 4, 4)?;
        let offset = if down { self.counts.len() + 1 + (self.next / 16) * 17 } else { self.next };
        let bounds = self.handle(BOUNDS, offset * 4, (experts as usize + 1) * 4, 4)?;
        let tmp = if plan.needs_fix {
            Some(self.handle(TMP, 0, plan.grid as usize * width as usize * 128 * 4, 4)?)
        } else {
            None
        };
        Ok(ProjectHandles { weights: wh, packed: ph, out: oh, ids, bounds, tmp })
    }
    fn project_commands(plan: &ProjectPlan, h: &ProjectHandles, width: u32) -> Result<Vec<QueuedCommand>> {
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::Project(
            plan.function,
            plan.layout,
            plan.grid,
            Self::project_arguments(plan, h, width),
        ));
        if let Some(tmp) = h.tmp {
            cmds.push(QueuedCommand::Fixup(plan.fixup, plan.grid, Self::fixup_arguments(plan, h, tmp, width)));
        }
        Ok(cmds)
    }
    pub(crate) fn project_arguments(plan: &ProjectPlan, h: &ProjectHandles, width: u32) -> ffi::MmqArguments {
        let (l, experts, maxr) = (plan.layout, plan.experts, plan.maxr);
        let buffers = ffi::MmqGroupBuffers { weights: h.weights, packed: h.packed, output: h.out, tmp: h.tmp };
        let routing = ffi::MmqGroupRouting { ids: h.ids, bounds: h.bounds };
        ffi::MmqArguments::original_group(buffers, routing, l, ffi::MmqGroupShape { experts, max_rows: maxr, width })
    }
    pub(crate) fn fixup_arguments(
        plan: &ProjectPlan,
        h: &ProjectHandles,
        tmp: ffi::BufferHandle,
        width: u32,
    ) -> ffi::MmqFixupArguments {
        let (l, experts, maxr) = (plan.layout, plan.experts, plan.maxr);
        let routing = ffi::MmqGroupRouting { ids: h.ids, bounds: h.bounds };
        ffi::MmqFixupArguments::original_group(
            routing,
            h.out,
            tmp,
            l,
            ffi::MmqGroupShape { experts, max_rows: maxr, width },
        )
    }
    /// Same complete exponent scan with separate role bits. Gate outranks Up
    /// after the one successful GU/fixup drain, without introducing a D2H failure
    /// during numerical arbitration. All nr*1280 real words are inspected.
    fn finish_gate_up(
        &self,
        b: &OriginalGroupBank<'ctx>,
        mut cmds: Vec<QueuedCommand>,
        source: ffi::BufferHandle,
        nr: u32,
    ) -> Result<()> {
        let status = self.workspace.handle(STATUS, 4, 4)?;
        cmds.push(self.workspace.zero_command(STATUS, 4)?);
        cmds.push(QueuedCommand::OriginalHelper(
            b.gu_finite.ok_or(Error::ContextPoisoned)?,
            nr * GroupWidths::active().gate_up(),
            ffi::MmqResidentArguments::finite(source, status, 0, nr * GroupWidths::active().gate_up(), 0),
        ));
        match self.workspace.run_queued(cmds, Some(status))? {
            0 => Ok(()),
            1 | 3 => Err(Error::NonFiniteMmqOutput("Gate")),
            2 => Err(Error::NonFiniteMmqOutput("Up")),
            _ => Err(Error::InvalidDriverValue("Original GU finite witness")),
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
        if self.completed || self.staged == 0 || self.staged != (self.counts.len() - self.next).min(16) {
            return Err(Error::InvalidProjectionShape);
        }
        let formats = self.formats.ok_or(Error::InvalidProjectionShape)?;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        self.zero_weight_slots(formats)?;
        self.gate_up_phase(formats, nr)?;
        self.project(
            ProjectSpec { format: formats[2], down: true, width: self.width(formats[2])? },
            ProjectSlots { weights: WD, packed: HQ, out: D },
        )?;
        self.completed = true;
        Ok(OriginalMmqOutput { layer: self })
    }
    fn zero_weight_slots(&self, formats: [MmqFormat; 3]) -> Result<()> {
        self.bank()?;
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
        Ok(())
    }
    /// Gate/Up projection, SwiGLU and the quantization of its hidden output.
    fn gate_up_phase(&self, formats: [MmqFormat; 3], nr: u32) -> Result<()> {
        self.project(
            ProjectSpec { format: formats[0], down: false, width: self.width(formats[0])? },
            ProjectSlots { weights: WG, packed: XQ, out: GU },
        )?;
        let b = self.bank()?;
        let w = GroupWidths::active();
        let gu = self.handle(GU, w.gate_up_bytes(self.bounds[self.next] as usize), w.gate_up_bytes(nr as usize), 4)?;
        let h = self.handle(H, 0, w.ff_bytes(nr as usize), 4)?;
        let mut cmds = commands()?;
        cmds.push(QueuedCommand::OriginalSwiglu(
            b.swiglu.ok_or(Error::ContextPoisoned)?,
            nr,
            ffi::MmqOriginalSwigluArguments::new(gu, h, nr),
        ));
        self.finite(cmds, FiniteScan { source: h, amount: w.ff() as usize * nr as usize, q8: false, label: "SwiGLU" })?;
        self.quantize(QuantizeSlots { input: H, packed: HQ, ids: None }, nr, w.ff())
    }
    pub fn finish_group(&mut self) -> Result<()> {
        if !self.completed || self.staged != (self.counts.len() - self.next).min(16) || self.staged == 0 {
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
        if self.next != self.counts.len() || self.staged != 0 { Err(Error::InvalidProjectionShape) } else { Ok(()) }
    }
}
