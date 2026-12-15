//! Stream-all execution on OriginalMmqLayer: enqueues the per-group zeroing, gate/up, SwiGLU, hidden quantize and
//! down launches with finite scans, then drains the stream and arbitrates the four status words per group.

use leleka_model_profile::MAX_EXPERTS;

use crate::mmq::resident::original_group::GroupWidths;

use super::{
    Command, D, Error, GU, H, HQ, MmqFormat, OriginalGpuStream, OriginalGroupBank, OriginalMmqLayer,
    OriginalStreamAllLayer, Producer, ProjectSlots, ProjectSpec, Result, Transport, WD, WG, XQ, combine, ffi, layout,
};

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(super) fn enqueue_global_group(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        formats: [MmqFormat; 3],
    ) -> Result<()> {
        let group = self.next / 16;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        self.enqueue_zeroes(transport, stream, group, (gu, down))?;
        self.enqueue_global_gate_up(transport, stream, formats[0])?;
        let h = self.enqueue_hidden_checks(transport, stream, (group, nr))?;
        self.enqueue_quantize_phase(transport, stream, (group, nr), h)?;
        self.enqueue_global_project(
            transport,
            stream,
            ProjectSpec { format: formats[2], down: true, width: self.width(formats[2])? },
            ProjectSlots { weights: WD, packed: HQ, out: D },
        )?;
        self.enqueue_down_finite(transport, stream, (group, nr))
    }
    /// The Gate/Up projection of the staged group: the IQ1_M dot, or the grouped MMQ of the other formats.
    fn enqueue_global_gate_up(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        format: MmqFormat,
    ) -> Result<()> {
        if format == MmqFormat::Iq1MGateUp {
            return transport.enqueue(self.iq1m_gate_up_command()?, stream);
        }
        let spec = ProjectSpec { format, down: false, width: self.width(format)? };
        self.enqueue_global_project(transport, stream, spec, ProjectSlots { weights: WG, packed: XQ, out: GU })
    }
    /// Zero the four group flags and the gate/up and down weight slots.
    fn enqueue_zeroes(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        group: usize,
        (gu, down): (usize, usize),
    ) -> Result<()> {
        for stage in 0..4 {
            let flag = transport.flag(group, stage)?;
            transport.enqueue(
                Command::Helper(self.workspace.kernel(0)?, 1, ffi::MmqResidentArguments::zero(flag, 1)),
                stream,
            )?;
        }
        for (index, bytes) in [(WG, gu * 2 * self.staged), (WD, down * self.staged)] {
            let h = self.handle(index, bytes, 4096, 4)?;
            transport.enqueue(
                Command::Helper(self.workspace.kernel(0)?, 1024, ffi::MmqResidentArguments::zero(h, 1024)),
                stream,
            )?;
        }
        Ok(())
    }
    /// The gate/up finite scan and the SwiGLU with its own finite scan; returns the hidden handle.
    fn enqueue_hidden_checks(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        (group, nr): (usize, u32),
    ) -> Result<ffi::BufferHandle> {
        let b = self.bank()?;
        let w = GroupWidths::active();
        let (start, count) = (self.bounds[self.next] as usize, nr as usize);
        let gu_source = self.handle(GU, w.gate_up_bytes(start), w.gate_up_bytes(count), 4)?;
        let gu_flag = transport.flag(group, 0)?;
        transport.enqueue(
            Command::Helper(
                b.gu_finite.ok_or(Error::ContextPoisoned)?,
                nr * w.gate_up(),
                ffi::MmqResidentArguments::finite(gu_source, gu_flag, 0, nr * w.gate_up(), 0),
            ),
            stream,
        )?;
        let h = self.handle(H, 0, w.ff_bytes(count), 4)?;
        self.enqueue_swiglu(b, transport, stream, (gu_source, h, nr))?;
        self.enqueue_hidden_finite(transport, stream, (group, nr), h)?;
        Ok(h)
    }
    fn enqueue_hidden_finite(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        (group, nr): (usize, u32),
        h: ffi::BufferHandle,
    ) -> Result<()> {
        let h_flag = transport.flag(group, 1)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                nr * GroupWidths::active().ff(),
                ffi::MmqResidentArguments::finite(h, h_flag, 0, nr * GroupWidths::active().ff(), 0),
            ),
            stream,
        )
    }
    fn enqueue_swiglu(
        &self,
        b: &OriginalGroupBank<'ctx>,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        (gu_source, h, nr): (ffi::BufferHandle, ffi::BufferHandle, u32),
    ) -> Result<()> {
        transport.enqueue(
            Command::Swiglu(
                b.swiglu.ok_or(Error::ContextPoisoned)?,
                nr,
                ffi::MmqOriginalSwigluArguments::new(gu_source, h, nr),
            ),
            stream,
        )
    }
    /// Quantize the hidden output (zeroed target, then the indexed quantizer) and scan the quantized bytes.
    fn enqueue_quantize_phase(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        (group, nr): (usize, u32),
        h: ffi::BufferHandle,
    ) -> Result<()> {
        let ql = layout(MmqFormat::Iq4NlDown, GroupWidths::active().hidden(), nr, 64)?;
        let q = self.handle(HQ, 0, ql.packed, 16)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(0)?,
                (ql.packed / 4) as u32,
                ffi::MmqResidentArguments::zero(q, (ql.packed / 4) as u32),
            ),
            stream,
        )?;
        let args = ffi::MmqQuantArguments::original_indexed(h, None, q, ql);
        transport.enqueue(Command::Quantize(self.quantizer()?, ql, args), stream)?;
        let q_flag = transport.flag(group, 2)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                (ql.packed / 4) as u32,
                ffi::MmqResidentArguments::finite(q, q_flag, 1, (ql.payload / 144) as u32, (128 * 144) as u32),
            ),
            stream,
        )
    }
    fn enqueue_down_finite(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        (group, nr): (usize, u32),
    ) -> Result<()> {
        let d = self.handle(D, 0, GroupWidths::active().hidden_bytes(nr as usize), 4)?;
        let d_flag = transport.flag(group, 3)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                nr * GroupWidths::active().hidden(),
                ffi::MmqResidentArguments::finite(d, d_flag, 0, nr * GroupWidths::active().hidden(), 0),
            ),
            stream,
        )
    }
    pub(super) fn enqueue_global_project(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        spec: ProjectSpec,
        slots: ProjectSlots,
    ) -> Result<()> {
        let ProjectSpec { format, down, width } = spec;
        let ProjectSlots { weights, packed, out } = slots;
        let b = self.bank()?;
        let plan = self.project_plan(b, format, down, width)?;
        let h = self.project_handles(&plan, (weights, packed, out), (down, width))?;
        let args = Self::project_arguments(&plan, &h, width);
        transport.enqueue(Command::Project(plan.function, plan.layout, plan.grid, args), stream)?;
        if let Some(tmp) = h.tmp {
            let args = Self::fixup_arguments(&plan, &h, tmp, width);
            transport.enqueue(Command::Fixup(plan.fixup, plan.grid, args), stream)?;
        }
        Ok(())
    }
    pub fn execute_original_stream_all(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        forward: &mut crate::OriginalStreamAllForward<'_, '_, '_, '_, 'ctx>,
        layer: OriginalStreamAllLayer<'_>,
        host_allowance: usize,
    ) -> Result<()> {
        let OriginalStreamAllLayer { layer, experts, formats } = layer;
        self.check_stream_all_request(read, experts)?;
        let transport = Transport::new(self.workspace.context, experts.len().div_ceil(16), host_allowance)?;
        let mut producer = Producer { layer: self, transport, formats, experts, layer_id: layer };
        let operation = forward.consume_layer_grouped(read.lease(), layer, experts, &mut producer);
        let succeeded = operation.is_ok();
        let drained = forward.with_compute(|stream| Self::drain_stream_all(&mut producer, stream, succeeded));
        let result = combine(operation, drained);
        if result.is_err() {
            producer.layer.next = 0;
            producer.layer.completed = true;
        }
        let close = producer.transport.close_inner();
        combine(result, close)
    }
    fn check_stream_all_request(
        &self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        experts: &[u32],
    ) -> Result<()> {
        if !read.context_matches(self.workspace.context)
            || experts.len() != self.counts.len()
            || experts.is_empty()
            || experts.len() > MAX_EXPERTS as usize
            || experts.windows(2).any(|p| p[0] >= p[1])
            || experts.iter().any(|e| *e >= MAX_EXPERTS)
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    /// Wait for the stream; when every group was produced, read and interpret its four status words.
    fn drain_stream_all(
        producer: &mut Producer<'_, '_, 'ctx>,
        stream: &mut OriginalGpuStream<'_>,
        succeeded: bool,
    ) -> Result<()> {
        if !succeeded {
            let wait = stream.synchronize();
            producer.transport.drained = wait.is_ok();
            return wait;
        }
        let flags = producer.transport.statuses(stream)?;
        for group in flags.as_chunks::<16>().0.iter() {
            Self::arbitrate_group_status(group.as_chunks::<4>().0)?;
        }
        Ok(())
    }
    /// The gate/up, SwiGLU, Q8 and Down status words of one group, in the order they are arbitrated.
    fn arbitrate_group_status(words: &[[u8; 4]]) -> Result<()> {
        let [gu, h, q, down] = [words[0], words[1], words[2], words[3]].map(u32::from_le_bytes);
        Self::gate_up_status(gu)?;
        Self::hidden_status(h)?;
        Self::q8_status(q)?;
        Self::down_status(down)
    }
    fn gate_up_status(gu: u32) -> Result<()> {
        match gu {
            0 => Ok(()),
            1 | 3 => Err(Error::NonFiniteMmqOutput("Gate")),
            2 => Err(Error::NonFiniteMmqOutput("Up")),
            _ => Err(Error::InvalidDriverValue("Original GU finite witness")),
        }
    }
    fn hidden_status(h: u32) -> Result<()> {
        match h {
            0 => Ok(()),
            1 => Err(Error::NonFiniteMmqOutput("SwiGLU")),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
    fn q8_status(q: u32) -> Result<()> {
        match q {
            0 => Ok(()),
            1 | 3 => Err(Error::InvalidQ8Activation),
            2 => Err(Error::InvalidDriverValue("Original grouped Q8 tail")),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
    fn down_status(down: u32) -> Result<()> {
        match down {
            0 => Ok(()),
            1 => Err(Error::NonFiniteMmqOutput("Down")),
            _ => Err(Error::InvalidDriverValue("Original grouped finite status")),
        }
    }
}
