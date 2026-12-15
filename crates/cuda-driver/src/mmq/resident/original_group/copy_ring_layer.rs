//! Copy-ring execution of an `OriginalMmqLayer`: preflight, stage-ahead, gather and the enqueue of each group's
//! kernels while the ring streams the experts in (projection launches and status words: `copy_ring_projection`).

use super::{
    D, Error, GU, GatherDest, GroupArena, GroupWidths, H, HQ, MmqFormat, OriginalMmqCopySchedule, OriginalMmqLayer,
    ProjectSlots, ProjectSpec, Result, RingExperts, TMP, WD, WG, XQ, copy_ring, ffi, layout,
};
use crate::combine;

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// Execute the actual ascending expert layer through Original's copy ring.
    /// The actual read/arena and registered bank remain retained until BOTH stream
    /// drains; no Down product is published before every whole numerical guard.
    pub fn execute_original_copy_ring(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        schedule: &mut OriginalMmqCopySchedule<'ctx>,
        experts: RingExperts<'_, 'ctx>,
    ) -> Result<()> {
        let (formats, sources) = (experts.formats, experts.sources);
        if let Err(e) = self.copy_ring_preflight(read, sources.len()) {
            schedule.trace_refusal(experts.layer, "layer.preflight", (sources.len(), (0, 0, 0, self.counts.len())), &e);
            return Err(e);
        }
        let groups = self.counts.len().div_ceil(16);
        let init_span = crate::host_profile::span("ring.init");
        let mut ring = copy_ring::Ring::new(self.workspace.context, read, schedule, experts, groups)?;
        drop(init_span);
        let operation = self.stream_through_ring(&mut ring, read, formats, sources.len());
        let close_span = crate::host_profile::span("ring.close");
        let close = ring.close();
        drop(close_span);
        if operation.is_err() || close.is_err() {
            // A failed layer cannot masquerade as a completed output or resume midway.
            // Numeric refusal does not poison Context; caller must discard this lease.
            self.next = 0;
            self.completed = true;
        }
        combine(operation, close)
    }

    fn copy_ring_preflight(&self, read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>, sources: usize) -> Result<()> {
        if self.next != 0
            || self.staged != 0
            || self.completed
            || self.formats.is_some()
            || sources != self.counts.len()
            || self.arena.is_none()
            || !read.context_matches(self.workspace.context)
            || read.rows() as u32 != self.total / GroupWidths::active().used()
        {
            return Err(Error::InvalidProjectionShape);
        }
        self.copy_ring_same_spans(read)
    }

    // Require the SAME genuine producer's group spans. A different arena with
    // identical shapes is not a substitute for this layer's affine Mixed source.
    fn copy_ring_same_spans(&self, read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>) -> Result<()> {
        for index in 0..TMP {
            let (a, n) = self.span(index)?;
            let (b, m) = GroupArena::span(read, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        Ok(())
    }

    /// Stages, gathers and enqueues every group of 16 experts, then drains and checks the group statuses.
    fn stream_through_ring(
        &mut self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        formats: [MmqFormat; 3],
        sources: usize,
    ) -> Result<()> {
        // The actual carved ring size determines the literal STAGE-1 lookahead.
        let stages = read.lease().copy_ring_slots()?;
        let lookahead = stages - 1;
        let mut staged = 0usize;
        for j in 0..sources {
            let stage_span = crate::host_profile::span("ring.stage");
            Self::ring_stage_ahead(ring, formats, (&mut staged, j + lookahead, sources))?;
            drop(stage_span);
            let gather_span = crate::host_profile::span("ring.gather");
            self.ring_gather(ring, j, formats)?;
            drop(gather_span);
            if self.staged < 16 && j + 1 < sources {
                continue;
            }
            let enqueue_span = crate::host_profile::span("ring.enqueue");
            self.ring_enqueue_group(ring, formats)?;
            drop(enqueue_span);
        }
        let statuses_span = crate::host_profile::span("ring.finish_statuses");
        let statuses = ring.finish_statuses()?;
        drop(statuses_span);
        Self::check_ring_statuses(statuses)
    }

    /// Stages experts up to `limit` (the literal STAGE-1 lookahead) that are not yet staged. With prefetched slots
    /// reserved in the ring (`LELEKA_PREFILL_RING_PREFETCH`) a copy that has no free slot yet waits for a later gather.
    fn ring_stage_ahead(
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        formats: [MmqFormat; 3],
        (staged, limit, sources): (&mut usize, usize, usize),
    ) -> Result<()> {
        while *staged < sources && *staged <= limit && ring.stage_room(*staged) {
            ring.stage_one(*staged, formats)?;
            *staged += 1;
        }
        Ok(())
    }

    fn ring_gather(&mut self, ring: &mut copy_ring::Ring<'_, 'ctx>, j: usize, formats: [MmqFormat; 3]) -> Result<()> {
        let b = self.bank()?;
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let wh = self.handle(WG, self.staged * gu * 2, gu * 2, 16)?;
        let dh = self.handle(WD, self.staged * down, down, 16)?;
        ring.gather(j, formats, b.gather.ok_or(Error::ContextPoisoned)?, GatherDest { gate_up: wh, down_out: dh })?;
        self.formats = Some(formats);
        self.staged += 1;
        Ok(())
    }

    /// Enqueues the whole Gate/Up, SwiGLU and Down chain of the staged group with its finite guards.
    fn ring_enqueue_group(&mut self, ring: &mut copy_ring::Ring<'_, 'ctx>, formats: [MmqFormat; 3]) -> Result<()> {
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        let group = self.next / 16;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        self.ring_enqueue_zeroes(ring, group, (gu, down))?;
        self.ring_enqueue_gate_up(ring, formats[0])?;
        let h = self.ring_enqueue_swiglu(ring, group, nr)?;
        self.ring_enqueue_down(ring, formats, (group, nr, h))?;
        // These are private enqueue cursors, NOT ready/finite publication. All
        // group flags remain independently owned until the final genuine drain.
        self.next += self.staged;
        self.staged = 0;
        self.formats = None;
        Ok(())
    }

    /// The Gate/Up projection of the staged group: the IQ1_M dot, or the grouped MMQ of the other formats.
    fn ring_enqueue_gate_up(&self, ring: &mut copy_ring::Ring<'_, 'ctx>, format: MmqFormat) -> Result<()> {
        if format == MmqFormat::Iq1MGateUp {
            return ring.enqueue(self.iq1m_gate_up_command()?);
        }
        let spec = ProjectSpec { format, down: false, width: self.width(format)? };
        self.enqueue_ring_project(ring, spec, ProjectSlots { weights: WG, packed: XQ, out: GU })
    }

    /// Clears the four group flags and the Gate/Up and Down weight scratch.
    fn ring_enqueue_zeroes(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        group: usize,
        (gu, down): (usize, usize),
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        for stage in 0..4 {
            let flag = ring.flag(group, stage)?;
            ring.enqueue(Command::Helper(self.workspace.kernel(0)?, 1, ffi::MmqResidentArguments::zero(flag, 1)))?;
        }
        for (index, bytes) in [(WG, gu * 2 * self.staged), (WD, down * self.staged)] {
            let h = self.handle(index, bytes, 4096, 4)?;
            ring.enqueue(Command::Helper(self.workspace.kernel(0)?, 1024, ffi::MmqResidentArguments::zero(h, 1024)))?;
        }
        Ok(())
    }

    /// Gate/Up finite guard, SwiGLU and its finite guard; returns the SwiGLU output handle.
    fn ring_enqueue_swiglu(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        group: usize,
        nr: u32,
    ) -> Result<ffi::BufferHandle> {
        use crate::ffi::original_enqueue::Command;
        let b = self.bank()?;
        let gu_source = self.ring_enqueue_gu_finite(ring, group, nr)?;
        let w = GroupWidths::active();
        let h = self.handle(H, 0, w.ff_bytes(nr as usize), 4)?;
        ring.enqueue(Command::Swiglu(
            b.swiglu.ok_or(Error::ContextPoisoned)?,
            nr,
            ffi::MmqOriginalSwigluArguments::new(gu_source, h, nr),
        ))?;
        let h_flag = ring.flag(group, 1)?;
        ring.enqueue(Command::Helper(
            self.workspace.kernel(1)?,
            nr * w.ff(),
            ffi::MmqResidentArguments::finite(h, h_flag, 0, nr * w.ff(), 0),
        ))?;
        Ok(h)
    }

    /// Finite guard over the Gate/Up output; returns its handle.
    fn ring_enqueue_gu_finite(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        group: usize,
        nr: u32,
    ) -> Result<ffi::BufferHandle> {
        use crate::ffi::original_enqueue::Command;
        let b = self.bank()?;
        let w = GroupWidths::active();
        let (start, count) = (self.bounds[self.next] as usize, nr as usize);
        let gu_source = self.handle(GU, w.gate_up_bytes(start), w.gate_up_bytes(count), 4)?;
        let gu_flag = ring.flag(group, 0)?;
        ring.enqueue(Command::Helper(
            b.gu_finite.ok_or(Error::ContextPoisoned)?,
            nr * w.gate_up(),
            ffi::MmqResidentArguments::finite(gu_source, gu_flag, 0, nr * w.gate_up(), 0),
        ))?;
        Ok(gu_source)
    }

    /// Quantizes the SwiGLU output `h`, projects Down and guards both results.
    fn ring_enqueue_down(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        formats: [MmqFormat; 3],
        (group, nr, h): (usize, u32, ffi::BufferHandle),
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        self.ring_enqueue_quantize(ring, group, (nr, h))?;
        self.enqueue_ring_project(
            ring,
            ProjectSpec { format: formats[2], down: true, width: self.width(formats[2])? },
            ProjectSlots { weights: WD, packed: HQ, out: D },
        )?;
        let w = GroupWidths::active();
        let d = self.handle(D, 0, w.hidden_bytes(nr as usize), 4)?;
        let d_flag = ring.flag(group, 3)?;
        ring.enqueue(Command::Helper(
            self.workspace.kernel(1)?,
            nr * w.hidden(),
            ffi::MmqResidentArguments::finite(d, d_flag, 0, nr * w.hidden(), 0),
        ))
    }

    /// Zeroes the Q8 scratch, quantizes the SwiGLU output `h` into it and guards the result.
    fn ring_enqueue_quantize(
        &self,
        ring: &mut copy_ring::Ring<'_, 'ctx>,
        group: usize,
        (nr, h): (u32, ffi::BufferHandle),
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        let ql = layout(MmqFormat::Iq4NlDown, GroupWidths::active().hidden(), nr, 64)?;
        let q = self.handle(HQ, 0, ql.packed, 16)?;
        ring.enqueue(Command::Helper(
            self.workspace.kernel(0)?,
            (ql.packed / 4) as u32,
            ffi::MmqResidentArguments::zero(q, (ql.packed / 4) as u32),
        ))?;
        let quantizer = self.workspace.experiment.as_ref().ok_or(Error::ContextPoisoned)?.quantizer;
        ring.enqueue(Command::Quantize(
            quantizer.ok_or(Error::ContextPoisoned)?,
            ql,
            ffi::MmqQuantArguments::original_indexed(h, None, q, ql),
        ))?;
        let q_flag = ring.flag(group, 2)?;
        ring.enqueue(Command::Helper(
            self.workspace.kernel(1)?,
            (ql.packed / 4) as u32,
            ffi::MmqResidentArguments::finite(q, q_flag, 1, (ql.payload / 144) as u32, (128 * 144) as u32),
        ))
    }
}
