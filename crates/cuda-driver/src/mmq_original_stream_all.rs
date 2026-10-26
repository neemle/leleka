//! Closed actual persistent MMQ bank producer for the global Original issuer.
//! Raw Stage members are read only by gather; copied group storage is then the
//! sole weight source. Every owned command/status survives the provided stream.
use super::*;
use crate::ffi::original_enqueue::{Api, Command};
use crate::original_expert_stager::{
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember,
};
use crate::original_gpu_schedule::OriginalGpuStream;
const COMMAND_CAP: usize = 2048;
struct Transport<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Api>,
    commands: Vec<Command>,
    status: Option<DeviceBuffer<'ctx>>,
    flags: Vec<u8>,
    submitted: bool,
    drained: bool,
}
impl<'ctx> Transport<'ctx> {
    fn new(context: &'ctx Context<'ctx>, groups: usize, host_allowance: usize) -> Result<Self> {
        if !(1..=32).contains(&groups) || context.is_poisoned() {
            return Err(Error::InvalidProjectionShape);
        }
        let mut owner = Self {
            context,
            api: None,
            commands: Vec::new(),
            status: None,
            flags: Vec::new(),
            submitted: false,
            drained: false,
        };
        owner
            .commands
            .try_reserve_exact(COMMAND_CAP)
            .map_err(|_| Error::HostAllocation)?;
        owner
            .flags
            .try_reserve_exact(groups * 16)
            .map_err(|_| Error::HostAllocation)?;
        owner.flags.resize(groups * 16, 0);
        let metadata = owner
            .commands
            .capacity()
            .checked_mul(std::mem::size_of::<Command>() + 512)
            .and_then(|n| {
                n.checked_add(owner.flags.capacity() + std::mem::size_of::<Self>() + 1024)
            })
            .ok_or(Error::BudgetExceeded)?;
        if owner.commands.capacity() > COMMAND_CAP
            || metadata > host_allowance
            || metadata > 16 << 20
        {
            return Err(Error::BudgetExceeded);
        }
        let required = (groups * 16)
            .checked_add(128 << 20)
            .ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        owner.api = Some(Api::load()?);
        owner.status = Some(context.allocate(groups * 16)?);
        Ok(owner)
    }
    fn flag(&self, group: usize, stage: usize) -> Result<ffi::BufferHandle> {
        if stage >= 4 {
            return Err(Error::InvalidProjectionShape);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            b.bytes,
            group
                .checked_mul(16)
                .and_then(|n| n.checked_add(stage * 4))
                .ok_or(Error::InvalidSize)?,
            4,
        )
    }
    fn enqueue(&mut self, command: Command, stream: &mut OriginalGpuStream<'_>) -> Result<()> {
        stream.validate_context(self.context)?;
        if self.context.is_poisoned() || self.commands.len() >= COMMAND_CAP {
            return Err(Error::ContextPoisoned);
        }
        self.commands.push(command);
        self.submitted = true;
        self.drained = false;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let command = self.commands.last_mut().ok_or(Error::ContextPoisoned)?;
        stream.with_enqueue(|s| api.enqueue(command, s))
    }
    fn statuses(&mut self, stream: &mut OriginalGpuStream<'_>) -> Result<&[u8]> {
        stream.validate_context(self.context)?;
        let wait = stream.synchronize();
        self.drained = wait.is_ok();
        wait?;
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter().inspect_err(|_| {
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copy = self
            .context
            .driver
            .api
            .copy_to(b.handle.ok_or(Error::ContextPoisoned)?, &mut self.flags);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        if sync.is_err() || pop.is_err() {
            self.drained = false;
        }
        combine(combine(copy, sync), pop)?;
        Ok(&self.flags)
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.submitted && !self.drained || self.context.is_poisoned() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(std::mem::take(&mut self.commands));
            std::mem::forget(std::mem::take(&mut self.flags));
            if let Some(v) = self.api.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.status.take() {
                std::mem::forget(v);
            }
            return Err(Error::ContextPoisoned);
        }
        self.commands.clear();
        self.api.take();
        self.status.take().map_or(Ok(()), DeviceBuffer::release)
    }
}
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
struct Producer<'producer, 'layer, 'ctx> {
    layer: &'producer mut OriginalMmqLayer<'layer, 'ctx>,
    transport: Transport<'ctx>,
    formats: [MmqFormat; 3],
    experts: &'producer [u32],
    layer_id: u8,
}
impl Drop for Producer<'_, '_, '_> {
    fn drop(&mut self) {
        if self.transport.submitted && !self.transport.drained
            || self.transport.context.is_poisoned()
        {
            let workspace = &mut *self.layer.workspace;
            workspace.failed = true;
            workspace.functions = None;
            workspace.context.poison();
            workspace.context.retain_driver();
            std::mem::forget((
                workspace.original_group.take(),
                workspace.helper.take(),
                workspace.experiment.take(),
            ));
        }
    }
}
impl<'ctx> OriginalStreamAllGroupProducer<'ctx> for Producer<'_, '_, 'ctx> {
    fn validate(
        &self,
        context: &Context<'ctx>,
        rows: &crate::OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
    ) -> Result<()> {
        let p = &*self.layer;
        p.workspace.check()?;
        if !std::ptr::eq(context, p.workspace.context)
            || !std::ptr::eq(context, rows.context())
            || rows.is_failed()
            || layer != self.layer_id
            || rows.rows() as u32 != p.total / 10
            || p.next != 0
            || p.staged != 0
            || p.completed
            || p.formats.is_some()
            || p.arena.is_none()
            || self.experts.len() != p.counts.len()
        {
            return Err(Error::InvalidProjectionShape);
        }
        for index in 0..TMP {
            let (a, n) = p.span(index)?;
            let (b, m) = rows_group_span(rows, index)?;
            if n != m || a.qwen_address() != b.qwen_address() {
                return Err(Error::ContextMismatch);
            }
        }
        if self.formats[0] != self.formats[1]
            || !FORMATS[..5].contains(&self.formats[0])
            || !FORMATS[5..].contains(&self.formats[2])
        {
            return Err(Error::UnsupportedProjection);
        }
        Ok(())
    }
    fn gather(
        &mut self,
        member: &OriginalStreamAllMember<'_, 'ctx>,
        slot: usize,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let p = &mut *self.layer;
        if !std::ptr::eq(member.context(), p.workspace.context)
            || slot != p.staged
            || p.completed
            || p.next + p.staged >= self.experts.len()
            || member.expert() != self.experts[p.next + p.staged]
            || slot >= 16
        {
            return Err(Error::InvalidProjectionShape);
        }
        let gu = self.formats[0].layout(1)?.raw_weight;
        let down = self.formats[2].layout(1)?.raw_weight;
        let amount = gu
            .checked_mul(2)
            .and_then(|n| n.checked_add(down))
            .ok_or(Error::InvalidSize)?;
        let (blob, extent) = member.checked_blob()?;
        if extent < amount {
            return Err(Error::InvalidSize);
        }
        let raw = [
            blob.checked_subspan(extent, 0, gu)?,
            blob.checked_subspan(extent, gu, gu)?,
            blob.checked_subspan(extent, gu * 2, down)?,
        ];
        let wh = p.handle(WG, slot * gu * 2, gu * 2, 16)?;
        let dh = p.handle(WD, slot * down, down, 16)?;
        if wh.overlaps(gu * 2, dh, down) {
            return Err(Error::OutputAliasesInput);
        }
        for (i, h) in raw.iter().enumerate() {
            let n = if i < 2 { gu } else { down };
            h.validate_projection_extent(n, 16)?;
            p.reject_arena_alias(*h, n)?;
            if h.overlaps(n, wh, gu * 2) || h.overlaps(n, dh, down) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let f = p.bank()?.gather.ok_or(Error::ContextPoisoned)?;
        self.transport.enqueue(
            Command::Gather(
                f,
                (amount / 16) as u32,
                ffi::MmqOriginalGatherArguments::new(raw, wh, dh, gu, down),
            ),
            stream,
        )?;
        p.formats = Some(self.formats);
        p.staged += 1;
        Ok(())
    }
    fn project(
        &mut self,
        group: &OriginalStreamAllGatheredGroup<'_>,
        stream: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let p = &mut *self.layer;
        if group.first() != p.next
            || group.experts() != &self.experts[p.next..p.next + p.staged]
            || p.staged == 0
            || p.staged != (p.counts.len() - p.next).min(16)
        {
            return Err(Error::InvalidProjectionShape);
        }
        p.enqueue_global_group(&mut self.transport, stream, self.formats)?;
        p.next += p.staged;
        p.staged = 0;
        p.formats = None;
        Ok(())
    }
}
fn rows_group_span(
    rows: &crate::OriginalPromptRows<'_, '_, '_>,
    index: usize,
) -> Result<(ffi::BufferHandle, usize)> {
    use crate::PrefillPhase as P;
    match index {
        X => rows.common_span(crate::original_prefill_arena::OriginalPromptSpan::Mixed),
        ROW_IDS => rows.span(P::Moe, "src_dev"),
        IDENTITY => rows.span(P::Common, "ids_identity"),
        BOUNDS => rows.span(P::Common, "bounds_dev"),
        WG => rows.span(P::Common, "grp_gu"),
        WD => rows.span(P::Common, "grp_d"),
        GU => rows.span(P::Moe, "GU"),
        H => rows.span(P::Moe, "H"),
        HQ => rows.span(P::Moe, "Hq"),
        XQ => rows.span(P::Moe, "Xq"),
        D => rows.span(P::Moe, "Dm"),
        _ => Err(Error::InvalidProjectionShape),
    }
}

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    fn enqueue_global_group(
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
    fn enqueue_global_project(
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
