//! Builder of the MTP input prefix: queues the embedding norm, projections and broadcast one admitted phase at a time.
//! Its drain uploads inputs, runs the queue, reads the status words and turns the first nonzero one into a refusal.

use super::{
    Admission, Arguments, Command, Context, DenseFormat, DeviceBuffer, Drained, Error, MtpInputCompletion,
    MtpInputPrefix, MtpInputRefusal, MtpInputWorkspace, OPERATIONS, ProjectionKind, ProjectionSpec, QUANT, Result,
    SIZES, STAGES, admission, combine, ffi, projection_ranges, projection_shape, qwen_ffi, staging,
};

impl<'lease, 'ctx> MtpInputPrefix<'lease, 'ctx> {
    pub(super) fn weight(&self, weight: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
        let owned = self.workspace.handles()?;
        if !std::ptr::eq(self.workspace.context, weight.context) {
            return Err(Error::ContextMismatch);
        }
        if weight.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = weight.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 4)?;
        for (i, out) in owned.into_iter().enumerate() {
            if h.overlaps(bytes, out, SIZES[i]) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    pub(super) fn ready(&self, phase: usize) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.phase != phase {
            return Err(Error::InvalidQwenShape);
        }
        self.workspace.handles()?;
        Ok(())
    }
    pub(super) fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    pub(super) fn status(&self, index: usize) -> Result<ffi::BufferHandle> {
        self.workspace.handles()?[8].checked_subspan(52, index * 4, 4)
    }
    pub(super) fn finite(&mut self, source: ffi::BufferHandle, words: u32, index: usize) -> Result<()> {
        let function = self.workspace.kernels.as_ref().ok_or(Error::ContextPoisoned)?.guard[1];
        let status = self.status(index)?;
        self.commands.push(Command::Guard(
            function,
            words,
            ffi::MmqResidentArguments::finite(source, status, 0, words, 0),
        ));
        self.checks = index + 1;
        Ok(())
    }
    pub fn embedding_norm(&mut self, weight: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(0)?;
            self.weight(weight, 10240)?;
            let workspace = &*self.workspace;
            let buffers = [workspace.buffer(0)?, weight, workspace.buffer(2)?];
            queue_qwen(workspace, &mut self.commands, 0, buffers)?;
            self.finite(self.workspace.handles()?[2], 2560, 0)?;
            self.weights.push(weight);
            self.phase = 1;
            Ok(())
        })();
        self.latch(result)
    }
    pub(super) fn projection(
        &mut self,
        weight: &'lease DeviceBuffer<'lease>,
        source: ffi::BufferHandle,
        output: ffi::BufferHandle,
        quant_index: usize,
    ) -> Result<()> {
        let w = self.weight(weight, 6_963_200)?;
        let shape = square_shape()?;
        projection_ranges(ProjectionKind::Dense(DenseFormat::Q8_0), &shape, [w, source, output])?;
        let handles = self.workspace.handles()?;
        let status = self.status(quant_index)?;
        let kernels = self.workspace.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        self.commands.push(Command::Quant(
            kernels.quant,
            shape.quant_grid,
            ffi::Q8QuantizeArguments::new(source, handles[7], status, 2560),
        ));
        self.commands.push(Command::Common(
            kernels.project,
            shape.projection_grid,
            ffi::ProjectionArguments::new(w, handles[7], output, 2560, 2560),
        ));
        self.finite(output, 2560, quant_index + 1)?;
        self.weights.push(weight);
        Ok(())
    }
    pub fn embedding_projection(&mut self, weight: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(1)?;
            let h = self.workspace.handles()?;
            self.projection(weight, h[2], h[3], 1)?;
            self.phase = 2;
            Ok(())
        })();
        self.latch(result)
    }
    pub fn hidden_norm(&mut self, weight: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(2)?;
            self.weight(weight, 40960)?;
            let workspace = &*self.workspace;
            let buffers = [workspace.buffer(1)?, weight, workspace.buffer(4)?];
            queue_qwen(workspace, &mut self.commands, 1, buffers)?;
            self.finite(self.workspace.handles()?[4], 10240, 3)?;
            self.weights.push(weight);
            self.phase = 3;
            Ok(())
        })();
        self.latch(result)
    }
    /// Exactly the next of four fixed original hidden projections; no caller range.
    pub fn hidden_projection(&mut self, weight: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            if !(3..=6).contains(&self.phase) {
                return Err(Error::InvalidQwenShape);
            }
            self.ready(self.phase)?;
            let i = self.phase - 3;
            let h = self.workspace.handles()?;
            let source = h[4].checked_subspan(40960, i * 10240, 10240)?;
            let output = h[5].checked_subspan(40960, i * 10240, 10240)?;
            self.projection(weight, source, output, 4 + 2 * i)?;
            self.phase += 1;
            Ok(())
        })();
        self.latch(result)
    }
    /// Drain only already admitted work, then arbitrate earlier numeric refusal.
    pub fn drain_prefix(self) -> Result<Option<MtpInputRefusal>> {
        let completed = self.drain(false)?;
        if let Some((error, _)) = completed.refusal {
            return Ok(Some(error));
        }
        if let Some(error) = completed.deferred {
            return Err(error);
        }
        Ok(None)
    }
    /// The broadcast stage: admit and queue the last Qwen kernel and its finite check.
    fn queue_broadcast(&mut self) -> Result<()> {
        self.ready(7)?;
        let workspace = &*self.workspace;
        let buffers = [workspace.buffer(5)?, workspace.buffer(3)?, workspace.buffer(6)?];
        queue_qwen(workspace, &mut self.commands, 2, buffers)?;
        self.finite(self.workspace.handles()?[6], 10240, 12)?;
        Ok(())
    }
    pub fn finish(mut self) -> Result<MtpInputCompletion<'lease, 'ctx>> {
        let admission = self.queue_broadcast();
        if let Err(error) = admission {
            self.refusal.get_or_insert(error);
        }
        let completed = self.drain(true)?;
        if completed.refusal.is_none()
            && let Some(error) = completed.deferred
        {
            return Err(error);
        }
        Ok(MtpInputCompletion {
            workspace: completed.workspace,
            _weights: completed.weights,
            statuses: completed.statuses,
            refusal: completed.refusal,
            values: completed.values,
            generation: completed.generation,
        })
    }
    pub(super) fn drain(mut self, final_output: bool) -> Result<Drained<'lease, 'ctx>> {
        let handles = self.workspace.handles()?;
        let generation = self.workspace.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let mut host = DrainStaging::new(final_output && self.checks == 13)?;
        if !self.commands.is_empty() {
            self.run_program(handles, &mut host)?;
        }
        let decoded = self.decode_witness(&host.statuses)?;
        let refusal = first_refusal(&decoded, self.checks);
        for (out, bytes) in host.values.iter_mut().zip(host.final_staging.as_chunks::<4>().0) {
            *out = f32::from_le_bytes(*bytes);
        }
        self.workspace.generation = generation;
        Ok(Drained {
            workspace: self.workspace,
            weights: self.weights,
            statuses: decoded,
            refusal,
            deferred: self.refusal,
            values: host.values.into_boxed_slice(),
            generation,
        })
    }
    /// Upload the inputs, run the whole program on the context, then read the status words (and the final
    /// streams) back after one completion fence.
    fn run_program(&mut self, handles: [ffi::BufferHandle; 9], host: &mut DrainStaging) -> Result<()> {
        let f = self.workspace.kernels.as_ref().ok_or(Error::ContextPoisoned)?.guard[0];
        let mut reset = ffi::MmqResidentArguments::zero(handles[8], 13);
        let context = self.workspace.context;
        let guard = context.enter().inspect_err(|_| {
            self.workspace.failed = true;
            context.poisoned.set(true);
        })?;
        let mut operation = self.launch_program(context, handles, (f, &mut reset));
        if operation.is_ok() {
            operation = context.driver.api.copy_to(handles[8], &mut host.statuses);
        }
        if operation.is_ok() && host.write_final {
            operation = context.driver.api.copy_to(handles[6], &mut host.final_staging);
        }
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        self.settle_drain(host, reset, [operation, sync, pop])
    }
    fn launch_program(
        &mut self,
        context: &Context<'_>,
        handles: [ffi::BufferHandle; 9],
        (f, reset): (ffi::FunctionHandle, &mut ffi::MmqResidentArguments),
    ) -> Result<()> {
        let mut operation = context.driver.api.copy_from(handles[0], &self.embedding);
        if operation.is_ok() && self.phase >= 3 {
            operation = context.driver.api.copy_from(handles[1], &self.streams);
        }
        if operation.is_ok() {
            operation = context.driver.api.launch_mmq_resident(f, 13, reset);
        }
        for command in &mut self.commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(context);
        }
        operation
    }
    fn settle_drain(
        &mut self,
        host: &mut DrainStaging,
        reset: ffi::MmqResidentArguments,
        [operation, sync, pop]: [Result<()>; 3],
    ) -> Result<()> {
        let context = self.workspace.context;
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.workspace.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((
                reset,
                std::mem::take(&mut self.commands),
                std::mem::take(&mut self.embedding),
                std::mem::take(&mut self.streams),
                std::mem::take(&mut host.statuses),
                std::mem::take(&mut host.final_staging),
                std::mem::take(&mut host.values),
                std::mem::take(&mut self.weights),
            ));
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain MTP input drain"));
        }
        combine(combine(operation, sync), pop)
    }
    /// The 13 status words; any bit outside the stage's allowed set, or any word past the checked prefix, is a
    /// corrupt witness that poisons the context.
    fn decode_witness(&mut self, statuses: &[u8]) -> Result<[u32; 13]> {
        let mut decoded = [0u32; 13];
        for (i, (out, bytes)) in decoded.iter_mut().zip(statuses.as_chunks::<4>().0).enumerate() {
            *out = u32::from_le_bytes(*bytes);
            let allowed = if QUANT.contains(&i) { 3 } else { 1 };
            if *out & !allowed != 0 || (i >= self.checks && *out != 0) {
                self.workspace.failed = true;
                self.workspace.context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("MTP input numeric witness"));
            }
        }
        Ok(decoded)
    }
}
/// Owned host staging of one drain: the status words and, for the final stage, the four output streams.
struct DrainStaging {
    statuses: Vec<u8>,
    final_staging: Vec<u8>,
    values: Vec<f32>,
    write_final: bool,
}
impl DrainStaging {
    fn new(write_final: bool) -> Result<Self> {
        let statuses = staging(52)?;
        let final_staging = staging(if write_final { 40960 } else { 0 })?;
        let mut values = Vec::new();
        values.try_reserve_exact(if write_final { 10240 } else { 0 }).map_err(|_| Error::HostAllocation)?;
        if write_final {
            values.resize(10240, 0.0);
        }
        Ok(Self { statuses, final_staging, values, write_final })
    }
}
/// The earliest set status word within the checked prefix, as a refusal with its stage name.
fn first_refusal(decoded: &[u32; 13], checks: usize) -> Option<(MtpInputRefusal, &'static str)> {
    decoded.iter().take(checks).enumerate().find(|(_, s)| **s != 0).map(|(i, _)| {
        (if QUANT.contains(&i) { MtpInputRefusal::InvalidQ8Activation } else { MtpInputRefusal::NonFinite }, STAGES[i])
    })
}
/// Admit and queue the fixed Qwen kernel `which` over three buffers (input, weight or second input, output).
fn queue_qwen(
    workspace: &MtpInputWorkspace<'_>,
    commands: &mut Vec<Command>,
    which: usize,
    buffers: [&DeviceBuffer<'_>; 3],
) -> Result<()> {
    let operation = OPERATIONS[which];
    let (_, layout, handles) = admission(
        workspace.context,
        &buffers,
        Admission {
            operation,
            layout: Ok(operation.layout()),
            asset: qwen_ffi::asset(operation),
            epsilon: 0.0,
            in_place: false,
        },
    )?;
    let f = workspace.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[which];
    commands.push(Command::Qwen(f, operation, Box::new(Arguments::with_layout(operation, layout, handles, 0.0))));
    Ok(())
}
fn square_shape() -> Result<crate::ProjectionShape> {
    projection_shape(ProjectionSpec { kind: ProjectionKind::Dense(DenseFormat::Q8_0), rows: 2560, columns: 2560 })
}
