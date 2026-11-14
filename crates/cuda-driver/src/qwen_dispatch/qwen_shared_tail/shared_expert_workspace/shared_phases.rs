//! STRA-338 size: the phases of `SharedExpertWorkspace::compose`, extracted in call order.

use super::{
    Command, DeviceBuffer, Error, Operation, ProjectionDims, ProjectionScratch, Result, SharedExpertWeights,
    SharedExpertWorkspace, SharedTailCompletion, append_finite, append_projection, combine, ffi, first_refusal,
    staging, status_spans,
};
use crate::CurrentGuard;

/// The projection shape of the shared gate and up projections.
const GATE_UP_DIMS: ProjectionDims = ProjectionDims { rows: 640, columns: 2560 };

/// The device spans one shared compose launches over: the workspace handles, the input handles and the twelve status
/// words.
#[derive(Clone, Copy)]
struct SharedSpans<'a> {
    handles: &'a [ffi::BufferHandle; 11],
    inputs: &'a [ffi::BufferHandle; 6],
    statuses: &'a [ffi::BufferHandle; 12],
}

/// Host buffers one compose stages through; leaked on an uncertain drain.
pub(super) struct SharedStaging {
    route: Vec<u8>,
    status: Vec<u8>,
    scalar: Vec<u8>,
    finals: Vec<u8>,
    values: Vec<f32>,
}

impl SharedStaging {
    pub(super) fn new(route_weights: &[f32; 10]) -> Result<Self> {
        let mut route = staging(40)?;
        for (value, out) in route_weights.iter().zip(route.as_chunks_mut::<4>().0) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        let status = staging(48)?;
        let scalar = staging(4)?;
        let finals = staging(10240)?;
        let mut values = Vec::new();
        values.try_reserve_exact(2560).map_err(|_| Error::HostAllocation)?;
        values.resize(2560, 0.0);
        Ok(Self { route, status, scalar, finals, values })
    }

    /// Decodes the twelve status words; a bit outside the permitted ones is a failed witness (`None`).
    fn status_words(&self) -> Option<[u32; 12]> {
        let mut result = [0u32; 12];
        for (out, bytes) in result.iter_mut().zip(self.status.as_chunks::<4>().0) {
            *out = u32::from_le_bytes(*bytes);
        }
        let bad = result.iter().enumerate().any(|(i, status)| {
            let permitted = if matches!(i, 0 | 2 | 5) { 3 } else { 1 };
            status & !permitted != 0
        });
        (!bad).then_some(result)
    }
}

impl<'ctx> SharedExpertWorkspace<'ctx> {
    /// The launches of one compose: gate/up projections, SwiGLU, down, scalar gate, scale and combine, each guarded.
    pub(super) fn shared_commands(
        &self,
        (activation, packed): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
        weights: &SharedExpertWeights<'_, '_>,
        (handles, inputs): (&[ffi::BufferHandle; 11], &[ffi::BufferHandle; 6]),
    ) -> Result<Vec<Command>> {
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(20).map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Guard(kernels.guard[0], 12, ffi::MmqResidentArguments::zero(handles[9], 12)));
        let statuses = status_spans(handles[9])?;
        self.append_gate_up(&mut commands, weights, (handles, inputs), &statuses)?;
        let spans = SharedSpans { handles, inputs, statuses: &statuses };
        self.append_down_and_combine(&mut commands, (activation, packed), weights, spans)?;
        Ok(commands)
    }

    fn append_gate_up(
        &self,
        commands: &mut Vec<Command>,
        weights: &SharedExpertWeights<'_, '_>,
        (handles, inputs): (&[ffi::BufferHandle; 11], &[ffi::BufferHandle; 6]),
        statuses: &[ffi::BufferHandle; 12],
    ) -> Result<()> {
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let gate = kernels.gu[weights.gu_kind[0].index()];
        let scratch = ProjectionScratch { quantized: handles[7], status: statuses[0] };
        append_projection(commands, gate, [inputs[1], inputs[0], handles[0]], scratch, GATE_UP_DIMS)?;
        append_finite(commands, kernels.guard[1], handles[0], statuses[1], 640);
        let up = kernels.gu[weights.gu_kind[1].index()];
        let scratch = ProjectionScratch { quantized: handles[7], status: statuses[2] };
        append_projection(commands, up, [inputs[2], inputs[0], handles[1]], scratch, GATE_UP_DIMS)?;
        append_finite(commands, kernels.guard[1], handles[1], statuses[3], 640);
        let swiglu = [self.buffer(0)?, self.buffer(1)?, self.buffer(2)?];
        self.append_qwen(commands, kernels.qwen[0], Operation::MoeSwiglu, &swiglu)?;
        append_finite(commands, kernels.guard[1], handles[2], statuses[4], 640);
        Ok(())
    }

    fn append_down_and_combine(
        &self,
        commands: &mut Vec<Command>,
        (activation, packed): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
        weights: &SharedExpertWeights<'_, '_>,
        spans: SharedSpans<'_>,
    ) -> Result<()> {
        let SharedSpans { handles, inputs, statuses } = spans;
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let down = kernels.down[weights.down_kind.index()];
        let scratch = ProjectionScratch { quantized: handles[8], status: statuses[5] };
        let dims = ProjectionDims { rows: 2560, columns: 640 };
        append_projection(commands, down, [inputs[3], handles[2], handles[3]], scratch, dims)?;
        append_finite(commands, kernels.guard[1], handles[3], statuses[6], 2560);
        let scalar = [activation, weights.scalar, self.buffer(4)?];
        self.append_qwen(commands, kernels.qwen[1], Operation::MoeSharedScalar, &scalar)?;
        append_finite(commands, kernels.guard[1], handles[4], statuses[7], 1);
        self.append_scale_and_combine(commands, packed, (handles, inputs), statuses)
    }

    fn append_scale_and_combine(
        &self,
        commands: &mut Vec<Command>,
        packed: &DeviceBuffer<'_>,
        (handles, inputs): (&[ffi::BufferHandle; 11], &[ffi::BufferHandle; 6]),
        statuses: &[ffi::BufferHandle; 12],
    ) -> Result<()> {
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let scale = [self.buffer(3)?, self.buffer(4)?, self.buffer(5)?];
        self.append_qwen(commands, kernels.qwen[2], Operation::MoeSharedScale, &scale)?;
        append_finite(commands, kernels.guard[1], handles[5], statuses[8], 2560);
        append_finite(commands, kernels.guard[1], inputs[5], statuses[9], 25600);
        append_finite(commands, kernels.guard[1], handles[10], statuses[10], 10);
        let combine = [packed, self.buffer(10)?, self.buffer(5)?, self.buffer(6)?];
        self.append_qwen(commands, kernels.qwen[3], Operation::MoeCombine, &combine)?;
        append_finite(commands, kernels.guard[1], handles[6], statuses[11], 2560);
        Ok(())
    }

    /// Enters the context for the drain; an enter failure fails the workspace.
    pub(super) fn enter_for_drain(&mut self) -> Result<CurrentGuard<'ctx, 'ctx>> {
        self.context.enter().inspect_err(|_| {
            self.failed = true;
            self.context.poisoned.set(true);
        })
    }

    /// All exact shapes/ranges/aliases/assets and owned staging precede the first write. These are blocking
    /// cuMemcpyDtoH calls, in one final drain phase, not async DMA.
    pub(super) fn drain_shared(
        &self,
        handles: &[ffi::BufferHandle; 11],
        commands: &mut [Command],
        st: &mut SharedStaging,
    ) -> Result<()> {
        self.context.driver.api.copy_from(handles[10], &st.route)?;
        for command in commands {
            command.launch(self.context)?;
        }
        self.context.driver.api.copy_to(handles[9], &mut st.status)?;
        self.context.driver.api.copy_to(handles[4], &mut st.scalar)?;
        self.context.driver.api.copy_to(handles[6], &mut st.finals)
    }

    /// Marks the workspace failed on any error; an uncertain drain leaks every host buffer.
    pub(super) fn settle_shared(
        &mut self,
        [operation, sync, pop]: [Result<()>; 3],
        (commands, st): (Vec<Command>, SharedStaging),
    ) -> Result<SharedStaging> {
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((commands, st));
            return combine(combine(operation, sync), pop).map(|()| unreachable!("failed drain"));
        }
        combine(combine(operation, sync), pop)?;
        Ok(st)
    }

    /// Validates the witness words and builds the completion from the drained staging.
    pub(super) fn finish_shared<'lease>(
        &'lease mut self,
        mut st: SharedStaging,
        generation: u64,
        keep: (SharedExpertWeights<'lease, 'lease>, &'lease DeviceBuffer<'lease>, &'lease DeviceBuffer<'lease>),
    ) -> Result<SharedTailCompletion<'lease, 'ctx>> {
        let Some(statuses) = st.status_words() else {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("shared-tail numeric witness"));
        };
        let scalar = f32::from_le_bytes(st.scalar.as_chunks::<4>().0[0]);
        for (value, bytes) in st.values.iter_mut().zip(st.finals.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        self.generation = generation;
        Ok(SharedTailCompletion::assemble(self, keep, (statuses, scalar, st.values), generation))
    }
}

impl<'lease, 'ctx> SharedTailCompletion<'lease, 'ctx> {
    fn assemble(
        workspace: &'lease mut SharedExpertWorkspace<'ctx>,
        (_weights, _activation, _packed): (
            SharedExpertWeights<'lease, 'lease>,
            &'lease DeviceBuffer<'lease>,
            &'lease DeviceBuffer<'lease>,
        ),
        (statuses, scalar, values): ([u32; 12], f32, Vec<f32>),
        generation: u64,
    ) -> Self {
        let refusal = first_refusal(statuses, scalar);
        let values = values.into_boxed_slice();
        Self { workspace, _weights, _activation, _packed, statuses, scalar, refusal, values, generation }
    }
}
