//! Moved out of the parent module by STRA-338: impl OriginalMmqLayer.

#[allow(unused_imports)]
use super::*;


impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    pub(super) fn enqueue_global_group(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        formats: [MmqFormat; 3],
    ) -> Result<()> {
        use crate::ffi::original_enqueue::Command;
        let group = self.next / 16;
        let nr = self.bounds[self.next + self.staged] - self.bounds[self.next];
        let gu = formats[0].layout(1)?.raw_weight;
        let down = formats[2].layout(1)?.raw_weight;
        for stage in 0..4 {
            let flag = transport.flag(group, stage)?;
            transport.enqueue(
                Command::Helper(
                    self.workspace.kernel(0)?,
                    1,
                    ffi::MmqResidentArguments::zero(flag, 1),
                ),
                stream,
            )?;
        }
        for (index, bytes) in [(WG, gu * 2 * self.staged), (WD, down * self.staged)] {
            let h = self.handle(index, bytes, 4096, 4)?;
            transport.enqueue(
                Command::Helper(
                    self.workspace.kernel(0)?,
                    1024,
                    ffi::MmqResidentArguments::zero(h, 1024),
                ),
                stream,
            )?;
        }
        self.enqueue_global_project(
            transport,
            stream,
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
        let gu_flag = transport.flag(group, 0)?;
        transport.enqueue(
            Command::Helper(
                b.gu_finite.ok_or(Error::ContextPoisoned)?,
                nr * 1280,
                ffi::MmqResidentArguments::finite(gu_source, gu_flag, 0, nr * 1280, 0),
            ),
            stream,
        )?;
        let h = self.handle(H, 0, nr as usize * 640 * 4, 4)?;
        transport.enqueue(
            Command::Swiglu(
                b.swiglu.ok_or(Error::ContextPoisoned)?,
                nr,
                ffi::MmqOriginalSwigluArguments::new(gu_source, h, nr),
            ),
            stream,
        )?;
        let h_flag = transport.flag(group, 1)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                nr * 640,
                ffi::MmqResidentArguments::finite(h, h_flag, 0, nr * 640, 0),
            ),
            stream,
        )?;
        let ql = layout(MmqFormat::Iq4NlDown, 2560, nr, 64)?;
        let q = self.handle(HQ, 0, ql.packed, 16)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(0)?,
                (ql.packed / 4) as u32,
                ffi::MmqResidentArguments::zero(q, (ql.packed / 4) as u32),
            ),
            stream,
        )?;
        transport.enqueue(
            Command::Quantize(
                self.workspace
                    .experiment
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .quantizer
                    .ok_or(Error::ContextPoisoned)?,
                ql,
                ffi::MmqQuantArguments::original_indexed(h, None, q, ql),
            ),
            stream,
        )?;
        let q_flag = transport.flag(group, 2)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                (ql.packed / 4) as u32,
                ffi::MmqResidentArguments::finite(
                    q,
                    q_flag,
                    1,
                    (ql.payload / 144) as u32,
                    (128 * 144) as u32,
                ),
            ),
            stream,
        )?;
        self.enqueue_global_project(
            transport,
            stream,
            formats[2],
            WD,
            HQ,
            D,
            true,
            self.width(formats[2])?,
        )?;
        let d = self.handle(D, 0, nr as usize * 2560 * 4, 4)?;
        let d_flag = transport.flag(group, 3)?;
        transport.enqueue(
            Command::Helper(
                self.workspace.kernel(1)?,
                nr * 2560,
                ffi::MmqResidentArguments::finite(d, d_flag, 0, nr * 2560, 0),
            ),
            stream,
        )?;
        Ok(())
    }
    pub(super) fn enqueue_global_project(
        &self,
        transport: &mut Transport<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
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
        transport.enqueue(
            Command::Project(
                f,
                l,
                grid,
                ffi::MmqArguments::original_group(
                    wh, ph, ids, bounds, oh, tmp, l, experts, maxr, width,
                ),
            ),
            stream,
        )?;
        if let Some(tmp) = tmp {
            transport.enqueue(
                Command::Fixup(
                    fix,
                    grid,
                    ffi::MmqFixupArguments::original_group(
                        ids, bounds, oh, tmp, l, experts, maxr, width,
                    ),
                ),
                stream,
            )?;
        }
        Ok(())
    }
    pub fn execute_original_stream_all(
        &mut self,
        read: &crate::OriginalDeviceGrRead<'_, '_, 'ctx>,
        forward: &mut crate::OriginalStreamAllForward<'_, '_, '_, '_, 'ctx>,
        layer: u8,
        experts: &[u32],
        formats: [MmqFormat; 3],
        host_allowance: usize,
    ) -> Result<()> {
        if !read.context_matches(self.workspace.context)
            || experts.len() != self.counts.len()
            || experts.is_empty()
            || experts.len() > 512
            || experts.windows(2).any(|p| p[0] >= p[1])
            || experts.iter().any(|e| *e >= 512)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let transport = Transport::new(
            self.workspace.context,
            experts.len().div_ceil(16),
            host_allowance,
        )?;
        let mut producer = Producer {
            layer: self,
            transport,
            formats,
            experts,
            layer_id: layer,
        };
        let operation = forward.consume_layer_grouped(read.lease(), layer, experts, &mut producer);
        let succeeded = operation.is_ok();
        let drained = forward.with_compute(|stream| {
            if !succeeded {
                let wait = stream.synchronize();
                producer.transport.drained = wait.is_ok();
                return wait;
            }
            let flags = producer.transport.statuses(stream)?;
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
        });
        let result = combine(operation, drained);
        if result.is_err() {
            producer.layer.next = 0;
            producer.layer.completed = true;
        }
        let close = producer.transport.close_inner();
        combine(result, close)
    }
}
