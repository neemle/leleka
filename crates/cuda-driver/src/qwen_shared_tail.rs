//! Experimental closed shared FFN/combine queue. Every arithmetic entry is original.
//! Runtime authenticates model/frame/route provenance; this module owns only transport.
use super::*;
use crate::{DenseFormat, ProjectionKind, ProjectionSpec, projection_ranges, projection_shape};

const SIZES: [usize; 11] = [2560, 2560, 2560, 10240, 4, 10240, 10240, 2880, 720, 48, 40];
const TOTAL: usize = 42_092;
const RESERVE: usize = 128 * 1024 * 1024;
const STAGES: [&str; 12] = [
    "gate-quant",
    "gate",
    "up-quant",
    "up",
    "hidden",
    "down-quant",
    "down",
    "scalar",
    "scaled",
    "routed-parts",
    "route-weights",
    "combined",
];
const OPERATIONS: [Operation; 4] = [
    Operation::MoeSwiglu,
    Operation::MoeSharedScalar,
    Operation::MoeSharedScale,
    Operation::MoeCombine,
];

/// Actual existing shared Gate/Up descriptors, selected independently per role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedGuKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
}
impl SharedGuKind {
    fn index(self) -> usize {
        match self {
            Self::Q4K => 0,
            Self::Q5K => 1,
            Self::Q6K => 2,
            Self::Iq4Xs => 3,
        }
    }
    pub fn weight_bytes(self) -> usize {
        match self {
            Self::Q4K => 921_600,
            Self::Q5K => 1_126_400,
            Self::Q6K => 1_344_000,
            Self::Iq4Xs => 870_400,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum SharedDownKind {
    Q8_0,
    Iq4Nl,
}
impl SharedDownKind {
    fn index(self) -> usize {
        match self {
            Self::Q8_0 => 0,
            Self::Iq4Nl => 1,
        }
    }
    pub fn weight_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 1_740_800,
            Self::Iq4Nl => 921_600,
        }
    }
}

/// Immutable whole weight owners. No numerical/model provenance is fabricated here.
pub struct SharedExpertWeights<'lease, 'ctx> {
    pub gate: &'lease DeviceBuffer<'ctx>,
    pub up: &'lease DeviceBuffer<'ctx>,
    pub down: &'lease DeviceBuffer<'ctx>,
    pub scalar: &'lease DeviceBuffer<'ctx>,
    pub gu_kind: [SharedGuKind; 2],
    pub down_kind: SharedDownKind,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedTailRefusal {
    InvalidQ8Activation,
    NonFinite,
    InvalidScalar,
}

/// Completed exclusive loan. A numeric refusal never exposes final model values.
/// Dropping this loan permits a completely overwritten next invocation.
pub struct SharedTailCompletion<'lease, 'ctx> {
    workspace: &'lease mut SharedExpertWorkspace<'ctx>,
    _weights: SharedExpertWeights<'lease, 'lease>,
    _activation: &'lease DeviceBuffer<'lease>,
    _packed: &'lease DeviceBuffer<'lease>,
    statuses: [u32; 12],
    scalar: f32,
    refusal: Option<(SharedTailRefusal, &'static str)>,
    values: Box<[f32]>,
    generation: u64,
}
impl SharedTailCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<SharedTailRefusal> {
        self.refusal.map(|x| x.0)
    }
    pub fn refusal_stage(&self) -> Option<&'static str> {
        self.refusal.map(|x| x.1)
    }
    pub fn into_final_values(self) -> std::result::Result<Box<[f32]>, SharedTailRefusal> {
        if let Some((error, _)) = self.refusal {
            return Err(error);
        }
        // The immutable generation is inseparable from the exclusive workspace loan.
        debug_assert_eq!(self.generation, self.workspace.generation);
        debug_assert!(self.statuses.iter().all(|status| *status == 0));
        debug_assert!(self.scalar.is_finite() && (0.0..=1.0).contains(&self.scalar));
        Ok(self.values)
    }
}
#[derive(Clone, Copy)]
enum ProjectionStyle {
    Common(ProjectionKind),
    Q5,
    Q6,
}
#[derive(Clone, Copy)]
struct Pair {
    quant: ffi::FunctionHandle,
    project: ffi::FunctionHandle,
    style: ProjectionStyle,
}
struct Kernels {
    gu: [Pair; 4],
    down: [Pair; 2],
    qwen: [ffi::FunctionHandle; 4],
    guard: [ffi::FunctionHandle; 2],
}

/// Eleven fixed owners. Original arithmetic modules stay in the genuine Context cache;
/// the finite helper module is owned here. Create before lazy expert cache growth.
pub struct SharedExpertWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    generation: u64,
    failed: bool,
}
impl Context<'_> {
    pub fn shared_expert_workspace(&self) -> Result<SharedExpertWorkspace<'_>> {
        SharedExpertWorkspace::new(self)
    }
}
impl<'ctx> SharedExpertWorkspace<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for operation in OPERATIONS {
            qwen_ffi::asset(operation)
                .ok_or(Error::UnsupportedQwenOperation)?
                .validate(operation)?;
        }
        let required = TOTAL.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| None),
            module: None,
            kernels: None,
            generation: 0,
            failed: false,
        };
        let result = (|| {
            for (i, size) in SIZES.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(size)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let common = |format| -> Result<Pair> {
                    let kind = ProjectionKind::Dense(format);
                    let (quant, project) = context.common_kernels(kind)?;
                    Ok(Pair {
                        quant,
                        project,
                        style: ProjectionStyle::Common(kind),
                    })
                };
                let q4 = common(DenseFormat::Q4_K)?;
                let q5 = context.q5_kernels()?;
                let q6 = context.q6_kernels()?;
                let xs = common(DenseFormat::IQ4_XS)?;
                let gu = [
                    q4,
                    Pair {
                        quant: q5.quantize,
                        project: q5.project,
                        style: ProjectionStyle::Q5,
                    },
                    Pair {
                        quant: q6.quantize,
                        project: q6.project,
                        style: ProjectionStyle::Q6,
                    },
                    xs,
                ];
                let down = [common(DenseFormat::Q8_0)?, common(DenseFormat::IQ4_NL)?];
                let mut qwen = [None; 4];
                for (i, operation) in OPERATIONS.into_iter().enumerate() {
                    let asset =
                        qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
                    qwen[i] = Some(registered(context, &context.qwen_kernels, asset)?.function);
                }
                let module = context.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                let finite = [
                    context.driver.api.mmq_resident_function(module, 0)?,
                    context.driver.api.mmq_resident_function(module, 1)?,
                ];
                Ok(Kernels {
                    gu,
                    down,
                    qwen: qwen.map(|x| x.expect("four closed entries resolved")),
                    guard: finite,
                })
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.kernels = Some(combine(load, pop)?);
            // Real module residency is implicit CUDA memory. Preserve the actual free reserve too.
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.handles()?;
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[i].as_ref().ok_or(Error::ContextPoisoned)
    }
    fn handles(&self) -> Result<[ffi::BufferHandle; 11]> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 11];
        for i in 0..11 {
            let buffer = self.buffer(i)?;
            if !std::ptr::eq(self.context, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != SIZES[i] {
                return Err(Error::InvalidQwenShape);
            }
            handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handles[i].validate_projection_extent(SIZES[i], 4)?;
            for j in 0..i {
                if handles[i].overlaps(SIZES[i], handles[j], SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(handles)
    }
    fn inputs(
        &self,
        activation: &DeviceBuffer<'_>,
        weights: &SharedExpertWeights<'_, '_>,
        packed: &DeviceBuffer<'_>,
        owned: [ffi::BufferHandle; 11],
    ) -> Result<[ffi::BufferHandle; 6]> {
        let buffers = [
            activation,
            weights.gate,
            weights.up,
            weights.down,
            weights.scalar,
            packed,
        ];
        let sizes = [
            10240,
            weights.gu_kind[0].weight_bytes(),
            weights.gu_kind[1].weight_bytes(),
            weights.down_kind.weight_bytes(),
            5120,
            102400,
        ];
        let mut handles = [owned[0]; 6];
        for (i, buffer) in buffers.into_iter().enumerate() {
            if !std::ptr::eq(self.context, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            handles[i] = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handles[i].validate_projection_extent(sizes[i], if i == 4 { 2 } else { 4 })?;
            for (j, h) in owned.into_iter().enumerate() {
                if handles[i].overlaps(sizes[i], h, SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            // Immutable inputs may share an owner as in the original per-role APIs.
            // Every output/scratch/status/route owner must be disjoint from all inputs.
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }

    /// Bounded completed queue, never a general asynchronous/operator API.
    /// Numeric flags are arbitrated in the original producer order after the final drain.
    pub fn compose<'lease>(
        &'lease mut self,
        activation: &'lease DeviceBuffer<'lease>,
        weights: SharedExpertWeights<'lease, 'lease>,
        packed: &'lease DeviceBuffer<'lease>,
        route_weights: &[f32; 10],
    ) -> Result<SharedTailCompletion<'lease, 'ctx>> {
        let handles = self.handles()?;
        let inputs = self.inputs(activation, &weights, packed, handles)?;
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let kernels = self.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut route = staging(40)?;
        for (value, out) in route_weights.iter().zip(route.as_chunks_mut::<4>().0) {
            out.copy_from_slice(&value.to_le_bytes());
        }
        let mut status_staging = staging(48)?;
        let mut scalar_staging = staging(4)?;
        let mut final_staging = staging(10240)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(2560)
            .map_err(|_| Error::HostAllocation)?;
        values.resize(2560, 0.0);
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(20)
            .map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Guard(
            kernels.guard[0],
            12,
            ffi::MmqResidentArguments::zero(handles[9], 12),
        ));
        let statuses = status_spans(handles[9])?;
        append_projection(
            &mut commands,
            kernels.gu[weights.gu_kind[0].index()],
            [inputs[1], inputs[0], handles[0]],
            handles[7],
            statuses[0],
            640,
            2560,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[0],
            statuses[1],
            640,
        );
        append_projection(
            &mut commands,
            kernels.gu[weights.gu_kind[1].index()],
            [inputs[2], inputs[0], handles[1]],
            handles[7],
            statuses[2],
            640,
            2560,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[1],
            statuses[3],
            640,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[0],
            Operation::MoeSwiglu,
            &[self.buffer(0)?, self.buffer(1)?, self.buffer(2)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[2],
            statuses[4],
            640,
        );
        append_projection(
            &mut commands,
            kernels.down[weights.down_kind.index()],
            [inputs[3], handles[2], handles[3]],
            handles[8],
            statuses[5],
            2560,
            640,
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[3],
            statuses[6],
            2560,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[1],
            Operation::MoeSharedScalar,
            &[activation, weights.scalar, self.buffer(4)?],
        )?;
        append_finite(&mut commands, kernels.guard[1], handles[4], statuses[7], 1);
        self.append_qwen(
            &mut commands,
            kernels.qwen[2],
            Operation::MoeSharedScale,
            &[self.buffer(3)?, self.buffer(4)?, self.buffer(5)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[5],
            statuses[8],
            2560,
        );
        append_finite(
            &mut commands,
            kernels.guard[1],
            inputs[5],
            statuses[9],
            25600,
        );
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[10],
            statuses[10],
            10,
        );
        self.append_qwen(
            &mut commands,
            kernels.qwen[3],
            Operation::MoeCombine,
            &[packed, self.buffer(10)?, self.buffer(5)?, self.buffer(6)?],
        )?;
        append_finite(
            &mut commands,
            kernels.guard[1],
            handles[6],
            statuses[11],
            2560,
        );
        // All exact shapes/ranges/aliases/assets and owned staging precede the first write.
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed = true;
                self.context.poisoned.set(true);
                return Err(error);
            }
        };
        let mut operation = self.context.driver.api.copy_from(handles[10], &route);
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(self.context);
        }
        // These are blocking cuMemcpyDtoH calls, in one final drain phase, not async DMA.
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[9], &mut status_staging);
        }
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[4], &mut scalar_staging);
        }
        if operation.is_ok() {
            operation = self
                .context
                .driver
                .api
                .copy_to(handles[6], &mut final_staging);
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((
                commands,
                route,
                status_staging,
                scalar_staging,
                final_staging,
                values,
            ));
            return combine(combine(operation, sync), pop).map(|()| unreachable!("failed drain"));
        }
        combine(combine(operation, sync), pop)?;
        let mut result = [0u32; 12];
        for (out, bytes) in result.iter_mut().zip(status_staging.as_chunks::<4>().0) {
            *out = u32::from_le_bytes(*bytes);
        }
        if result.iter().enumerate().any(|(i, status)| {
            let permitted = if matches!(i, 0 | 2 | 5) { 3 } else { 1 };
            status & !permitted != 0
        }) {
            self.failed = true;
            self.context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("shared-tail numeric witness"));
        }
        let scalar = f32::from_le_bytes(scalar_staging.as_chunks::<4>().0[0]);
        let refusal = first_refusal(result, scalar);
        for (value, bytes) in values.iter_mut().zip(final_staging.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        self.generation = generation;
        Ok(SharedTailCompletion {
            workspace: self,
            _weights: weights,
            _activation: activation,
            _packed: packed,
            statuses: result,
            scalar,
            refusal,
            values: values.into_boxed_slice(),
            generation,
        })
    }
    fn append_qwen(
        &self,
        commands: &mut Vec<Command>,
        function: ffi::FunctionHandle,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
    ) -> Result<()> {
        let (_, layout, handles) = admission(
            self.context,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        commands.push(Command::Qwen(
            function,
            operation,
            Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
        ));
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        for buffer in &mut self.buffers {
            if let Some(buffer) = buffer.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for SharedExpertWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
fn status_spans(status: ffi::BufferHandle) -> Result<[ffi::BufferHandle; 12]> {
    let mut result = [status; 12];
    for (i, slot) in result.iter_mut().enumerate() {
        *slot = status.checked_subspan(48, i * 4, 4)?;
    }
    Ok(result)
}
fn first_refusal(status: [u32; 12], scalar: f32) -> Option<(SharedTailRefusal, &'static str)> {
    for i in 0..12 {
        if status[i] != 0 {
            return Some((
                if matches!(i, 0 | 2 | 5) {
                    SharedTailRefusal::InvalidQ8Activation
                } else {
                    SharedTailRefusal::NonFinite
                },
                STAGES[i],
            ));
        }
        if i == 7 && (!scalar.is_finite() || !(0.0..=1.0).contains(&scalar)) {
            return Some((SharedTailRefusal::InvalidScalar, STAGES[i]));
        }
    }
    None
}
fn append_finite(
    commands: &mut Vec<Command>,
    function: ffi::FunctionHandle,
    source: ffi::BufferHandle,
    status: ffi::BufferHandle,
    words: u32,
) {
    commands.push(Command::Guard(
        function,
        words,
        ffi::MmqResidentArguments::finite(source, status, 0, words, 0),
    ));
}
fn append_projection(
    commands: &mut Vec<Command>,
    kernels: Pair,
    handles: [ffi::BufferHandle; 3],
    scratch: ffi::BufferHandle,
    status: ffi::BufferHandle,
    rows: usize,
    columns: usize,
) -> Result<()> {
    let (quant_grid, projection_grid, scratch_bytes) = match kernels.style {
        ProjectionStyle::Common(kind) => {
            let shape = projection_shape(ProjectionSpec {
                kind,
                rows,
                columns,
            })?;
            projection_ranges(kind, &shape, handles)?;
            (shape.quant_grid, shape.projection_grid, shape.scratch_bytes)
        }
        ProjectionStyle::Q5 => {
            let s = crate::q5_k_shape(rows, columns)?;
            (s.quant_grid, s.projection_grid, s.scratch_bytes)
        }
        ProjectionStyle::Q6 => {
            let s = crate::q6_k_shape(rows, columns)?;
            (s.quant_grid, s.projection_grid, s.scratch_bytes)
        }
    };
    scratch.validate_projection_extent(scratch_bytes, 4)?;
    status.validate_projection_extent(4, 4)?;
    commands.push(Command::Quant(
        kernels.quant,
        quant_grid,
        ffi::Q8QuantizeArguments::new(handles[1], scratch, status, columns as u32),
    ));
    match kernels.style {
        ProjectionStyle::Common(_) => commands.push(Command::Common(
            kernels.project,
            projection_grid,
            ffi::ProjectionArguments::new(
                handles[0],
                scratch,
                handles[2],
                rows as u32,
                columns as u32,
            ),
        )),
        ProjectionStyle::Q5 => commands.push(Command::Q5(
            kernels.project,
            projection_grid,
            ffi::Q5ProjectionArguments::new(
                handles[0],
                scratch,
                handles[2],
                rows as u32,
                columns as u32,
            ),
        )),
        ProjectionStyle::Q6 => commands.push(Command::Q6(
            kernels.project,
            projection_grid,
            ffi::Q6ProjectionArguments::new(
                handles[0],
                scratch,
                handles[2],
                rows as u32,
                columns as u32,
            ),
        )),
    }
    Ok(())
}
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Common(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Q5(ffi::FunctionHandle, u32, ffi::Q5ProjectionArguments),
    Q6(ffi::FunctionHandle, u32, ffi::Q6ProjectionArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}
impl Command {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, grid, a) => api.launch_mmq_resident(*f, *grid, a),
            Self::Quant(f, grid, a) => api.launch_q8_quantize(*f, *grid, a),
            Self::Common(f, grid, a) => api.launch_projection(*f, *grid, a),
            Self::Q5(f, grid, a) => api.launch_q5_projection(*f, *grid, a),
            Self::Q6(f, grid, a) => api.launch_q6_projection(*f, *grid, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qwen_shared_tail_gpu.rs"]
mod shared_tail_gpu;
