//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer.

#[allow(unused_imports)]
use super::*;

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// Execute the actual ascending expert layer through Original's copy ring.
    /// The actual read/arena and registered bank remain retained until BOTH stream
    /// drains; no Down product is published before every whole numerical guard.
    pub fn execute_original_copy_ring(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        layer: usize,
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        bank: std::rc::Rc<crate::MappedExpertBank<'ctx>>,
        formats: [MmqFormat; 3],
        sources: &[[leleka_model_format::qwen4exp::ResidentExpertBankSpan; 3]],
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        if self.next != 0
            || self.staged != 0
            || self.completed
            || self.formats.is_some()
            || sources.len() != self.counts.len()
            || self.arena.is_none()
            || !read.context_matches(self.workspace.context)
            || read.rows() as u32 != self.total / 10
        {
            return Err(Error::InvalidProjectionShape);
        }
        // Require the SAME genuine producer's group spans. A different arena with
        // identical shapes is not a substitute for this layer's affine Mixed source.
        for index in 0..TMP {
            let (a, n) = self.span(index)?;
            let (b, m) = GroupArena::span(read, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        let groups = self.counts.len().div_ceil(16);
        let mut ring = copy_ring::Ring::new(
            self.workspace.context,
            read,
            layer,
            schedule,
            bank,
            formats,
            sources,
            groups,
        )?;
        let operation = (|| {
            // The actual carved ring size determines the literal STAGE-1 lookahead.
            let stages = read.lease().copy_ring_slots()?;
            let lookahead = stages - 1;
            let mut staged = 0usize;
            for j in 0..sources.len() {
                while staged < sources.len() && staged <= j + lookahead {
                    ring.stage_one(staged, formats)?;
                    staged += 1;
                }
                let b = self.bank()?;
                let gu = formats[0].layout(1)?.raw_weight;
                let down = formats[2].layout(1)?.raw_weight;
                let wh = self.handle(WG, self.staged * gu * 2, gu * 2, 16)?;
                let dh = self.handle(WD, self.staged * down, down, 16)?;
                ring.gather(j, formats, b.gather.ok_or(Error::ContextPoisoned)?, wh, dh)?;
                self.formats = Some(formats);
                self.staged += 1;
                if self.staged < 16 && j + 1 < sources.len() {
                    continue;
                }
                let group = self.next / 16;
                let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
                for stage in 0..4 {
                    let flag = ring.flag(group, stage)?;
                    ring.enqueue(Command::Helper(
                        self.workspace.kernel(0)?,
                        1,
                        ffi::MmqResidentArguments::zero(flag, 1),
                    ))?;
                }
                for (index, bytes) in [(WG, gu * 2 * self.staged), (WD, down * self.staged)] {
                    let h = self.handle(index, bytes, 4096, 4)?;
                    ring.enqueue(Command::Helper(
                        self.workspace.kernel(0)?,
                        1024,
                        ffi::MmqResidentArguments::zero(h, 1024),
                    ))?;
                }
                self.enqueue_ring_project(
                    &mut ring,
                    formats[0],
                    WG,
                    XQ,
                    GU,
                    false,
                    self.width(formats[0])?,
                )?;
                let b = self.bank()?;
                let gu_source = self.handle(
                    GU,
                    self.bounds[self.next] as usize * 1280 * 4,
                    nr as usize * 1280 * 4,
                    4,
                )?;
                let gu_flag = ring.flag(group, 0)?;
                ring.enqueue(Command::Helper(
                    b.gu_finite.ok_or(Error::ContextPoisoned)?,
                    nr * 1280,
                    ffi::MmqResidentArguments::finite(gu_source, gu_flag, 0, nr * 1280, 0),
                ))?;
                let h = self.handle(H, 0, nr as usize * 640 * 4, 4)?;
                ring.enqueue(Command::Swiglu(
                    b.swiglu.ok_or(Error::ContextPoisoned)?,
                    nr,
                    ffi::MmqOriginalSwigluArguments::new(gu_source, h, nr),
                ))?;
                let h_flag = ring.flag(group, 1)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    nr * 640,
                    ffi::MmqResidentArguments::finite(h, h_flag, 0, nr * 640, 0),
                ))?;
                let ql = layout(MmqFormat::Iq4NlDown, 2560, nr, 64)?;
                let q = self.handle(HQ, 0, ql.packed, 16)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(0)?,
                    (ql.packed / 4) as u32,
                    ffi::MmqResidentArguments::zero(q, (ql.packed / 4) as u32),
                ))?;
                ring.enqueue(Command::Quantize(
                    self.workspace
                        .experiment
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?
                        .quantizer
                        .ok_or(Error::ContextPoisoned)?,
                    ql,
                    ffi::MmqQuantArguments::original_indexed(h, None, q, ql),
                ))?;
                let q_flag = ring.flag(group, 2)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    (ql.packed / 4) as u32,
                    ffi::MmqResidentArguments::finite(
                        q,
                        q_flag,
                        1,
                        (ql.payload / 144) as u32,
                        (128 * 144) as u32,
                    ),
                ))?;
                self.enqueue_ring_project(
                    &mut ring,
                    formats[2],
                    WD,
                    HQ,
                    D,
                    true,
                    self.width(formats[2])?,
                )?;
                let d = self.handle(D, 0, nr as usize * 2560 * 4, 4)?;
                let d_flag = ring.flag(group, 3)?;
                ring.enqueue(Command::Helper(
                    self.workspace.kernel(1)?,
                    nr * 2560,
                    ffi::MmqResidentArguments::finite(d, d_flag, 0, nr * 2560, 0),
                ))?;
                // These are private enqueue cursors, NOT ready/finite publication. All
                // group flags remain independently owned until the final genuine drain.
                self.next += self.staged;
                self.staged = 0;
                self.formats = None;
            }
            let flags = ring.finish_statuses()?;
            for group in flags.chunks_exact(16) {
                let words = group.as_chunks::<4>().0;
                let gu = u32::from_le_bytes(words[0]);
                let h = u32::from_le_bytes(words[1]);
                let q = u32::from_le_bytes(words[2]);
                let down = u32::from_le_bytes(words[3]);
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
            }
            Ok(())
        })();
        let close = ring.close();
        if operation.is_err() || close.is_err() {
            // A failed layer cannot masquerade as a completed output or resume midway.
            // Numeric refusal does not poison Context; caller must discard this lease.
            self.next = 0;
            self.completed = true;
        }
        combine(operation, close)
    }
    pub(super) fn enqueue_ring_project(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        format: MmqFormat,
        weights: usize,
        packed: usize,
        out: usize,
        down: bool,
        width: u32,
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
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
        ring.enqueue(Command::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::original_group(
                wh, ph, ids, bounds, oh, tmp, l, experts, maxr, width,
            ),
        ))?;
        if let Some(tmp) = tmp {
            ring.enqueue(Command::Fixup(
                fix,
                grid,
                ffi::MmqFixupArguments::original_group(
                    ids, bounds, oh, tmp, l, experts, maxr, width,
                ),
            ))?;
        }
        Ok(())
    }
}
