//! Closed original MTP input branch. Only admitted stages enter this queue.
//! The runtime retains genuine frame/role/source checks at their original seams.
use super::*;
use crate::{DenseFormat, ProjectionKind, ProjectionSpec, projection_ranges, projection_shape};

const SIZES: [usize; 9] = [10240, 40960, 10240, 10240, 40960, 40960, 40960, 2880, 52];
const TOTAL: usize = 197_492;
const RESERVE: usize = 128 * 1024 * 1024;
const OPERATIONS: [Operation; 3] = [
    Operation::MtpEmbeddingNorm,
    Operation::MtpHiddenNorm,
    Operation::MtpBroadcast,
];
const STAGES: [&str; 13] = [
    "embedding-norm",
    "embedding-quant",
    "embedding-projection",
    "hidden-norm",
    "hidden-0-quant",
    "hidden-0-projection",
    "hidden-1-quant",
    "hidden-1-projection",
    "hidden-2-quant",
    "hidden-2-projection",
    "hidden-3-quant",
    "hidden-3-projection",
    "broadcast",
];
const QUANT: [usize; 5] = [1, 4, 6, 8, 10];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpInputRefusal {
    NonFinite,
    InvalidQ8Activation,
}

struct Kernels {
    qwen: [ffi::FunctionHandle; 3],
    quant: ffi::FunctionHandle,
    project: ffi::FunctionHandle,
    guard: [ffi::FunctionHandle; 2],
}

/// Nine eagerly charged whole owners; no caller chooses dimensions or ranges.
pub struct MtpInputWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 9],
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    generation: u64,
    failed: bool,
}

/// A fixed ordered prefix; no command is launched by construction or appending.
pub struct MtpInputPrefix<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    weights: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    embedding: Vec<u8>,
    streams: Vec<u8>,
    phase: usize,
    checks: usize,
    refusal: Option<Error>,
}

/// Completed exclusive borrow; no usable stream is returned on numerical refusal.
pub struct MtpInputCompletion<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    _weights: Vec<&'lease DeviceBuffer<'lease>>,
    statuses: [u32; 13],
    refusal: Option<(MtpInputRefusal, &'static str)>,
    values: Box<[f32]>,
    generation: u64,
}
impl MtpInputCompletion<'_, '_> {
    pub fn numerical_refusal(&self) -> Option<MtpInputRefusal> {
        self.refusal.map(|r| r.0)
    }
    pub fn refusal_stage(&self) -> Option<&'static str> {
        self.refusal.map(|r| r.1)
    }
    pub fn into_streams(self) -> std::result::Result<Box<[f32]>, MtpInputRefusal> {
        if let Some((error, _)) = self.refusal {
            return Err(error);
        }
        debug_assert_eq!(self.workspace.generation, self.generation);
        debug_assert!(self.statuses.iter().all(|s| *s == 0));
        Ok(self.values)
    }
}
impl Context<'_> {
    pub fn mtp_input_workspace(&self) -> Result<MtpInputWorkspace<'_>> {
        MtpInputWorkspace::new(self)
    }
}
impl<'ctx> MtpInputWorkspace<'ctx> {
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
                let (quant, project) =
                    context.common_kernels(ProjectionKind::Dense(DenseFormat::Q8_0))?;
                let mut qwen = [None; 3];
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
                    qwen: [
                        qwen[0].ok_or(Error::ContextPoisoned)?,
                        qwen[1].ok_or(Error::ContextPoisoned)?,
                        qwen[2].ok_or(Error::ContextPoisoned)?,
                    ],
                    quant,
                    project,
                    guard: finite,
                })
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.kernels = Some(combine(load, pop)?);
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    fn handles(&self) -> Result<[ffi::BufferHandle; 9]> {
        if self.is_failed() || self.kernels.is_none() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 9];
        for (i, size) in SIZES.into_iter().enumerate() {
            let b = self.buffer(i)?;
            if !std::ptr::eq(self.context, b.context) {
                return Err(Error::ContextMismatch);
            }
            if b.bytes != size {
                return Err(Error::InvalidQwenShape);
            }
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            h.validate_projection_extent(size, 4)?;
            for (j, prior) in handles.iter().take(i).enumerate() {
                if h.overlaps(size, *prior, SIZES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            handles[i] = h;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|b| b.bytes).sum()
    }
    /// Owned host staging only. Acquire the first genuine weight at its original seam.
    pub fn begin<'lease>(
        &'lease mut self,
        embedding: &[f32],
        streams: &[f32],
    ) -> Result<MtpInputPrefix<'lease, 'ctx>> {
        self.handles()?;
        if embedding.len() != 2560 || streams.len() != 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding.iter().chain(streams).any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("MTP input finite source"));
        }
        self.generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let mut e = staging(10240)?;
        let mut r = staging(40960)?;
        for (v, out) in embedding.iter().zip(e.as_chunks_mut::<4>().0) {
            out.copy_from_slice(&v.to_le_bytes());
        }
        for (v, out) in streams.iter().zip(r.as_chunks_mut::<4>().0) {
            out.copy_from_slice(&v.to_le_bytes());
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(7)
            .map_err(|_| Error::HostAllocation)?;
        Ok(MtpInputPrefix {
            workspace: self,
            weights,
            commands,
            embedding: e,
            streams: r,
            phase: 0,
            checks: 0,
            refusal: None,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

impl<'lease, 'ctx> MtpInputPrefix<'lease, 'ctx> {
    fn weight(&self, weight: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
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
    fn ready(&self, phase: usize) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.phase != phase {
            return Err(Error::InvalidQwenShape);
        }
        self.workspace.handles()?;
        Ok(())
    }
    fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    fn status(&self, index: usize) -> Result<ffi::BufferHandle> {
        self.workspace.handles()?[8].checked_subspan(52, index * 4, 4)
    }
    fn finite(&mut self, source: ffi::BufferHandle, words: u32, index: usize) -> Result<()> {
        let function = self
            .workspace
            .kernels
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .guard[1];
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
            let operation = OPERATIONS[0];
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
            let f = workspace
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .qwen[0];
            self.commands.push(Command::Qwen(
                f,
                operation,
                Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
            ));
            self.finite(self.workspace.handles()?[2], 2560, 0)?;
            self.weights.push(weight);
            self.phase = 1;
            Ok(())
        })();
        self.latch(result)
    }
    fn projection(
        &mut self,
        weight: &'lease DeviceBuffer<'lease>,
        source: ffi::BufferHandle,
        output: ffi::BufferHandle,
        quant_index: usize,
    ) -> Result<()> {
        let w = self.weight(weight, 6_963_200)?;
        let shape = projection_shape(ProjectionSpec {
            kind: ProjectionKind::Dense(DenseFormat::Q8_0),
            rows: 2560,
            columns: 2560,
        })?;
        projection_ranges(
            ProjectionKind::Dense(DenseFormat::Q8_0),
            &shape,
            [w, source, output],
        )?;
        let handles = self.workspace.handles()?;
        let status = self.status(quant_index)?;
        let kernels = self
            .workspace
            .kernels
            .as_ref()
            .ok_or(Error::ContextPoisoned)?;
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
            let operation = OPERATIONS[1];
            let buffers = [workspace.buffer(1)?, weight, workspace.buffer(4)?];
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
            let f = workspace
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .qwen[1];
            self.commands.push(Command::Qwen(
                f,
                operation,
                Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
            ));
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
    pub fn finish(mut self) -> Result<MtpInputCompletion<'lease, 'ctx>> {
        let admission = (|| {
            self.ready(7)?;
            let workspace = &*self.workspace;
            let operation = OPERATIONS[2];
            let buffers = [
                workspace.buffer(5)?,
                workspace.buffer(3)?,
                workspace.buffer(6)?,
            ];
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
            let f = workspace
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .qwen[2];
            self.commands.push(Command::Qwen(
                f,
                operation,
                Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
            ));
            self.finite(self.workspace.handles()?[6], 10240, 12)?;
            Ok(())
        })();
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
    fn drain(mut self, final_output: bool) -> Result<Drained<'lease, 'ctx>> {
        let handles = self.workspace.handles()?;
        let generation = self
            .workspace
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let mut statuses = staging(52)?;
        let write_final = final_output && self.checks == 13;
        let mut final_staging = staging(if write_final { 40960 } else { 0 })?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(if write_final { 10240 } else { 0 })
            .map_err(|_| Error::HostAllocation)?;
        if write_final {
            values.resize(10240, 0.0);
        }
        if !self.commands.is_empty() {
            let f = self
                .workspace
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .guard[0];
            let mut reset = ffi::MmqResidentArguments::zero(handles[8], 13);
            let context = self.workspace.context;
            let guard = context.enter().inspect_err(|_| {
                self.workspace.failed = true;
                context.poisoned.set(true);
            })?;
            let mut operation = context.driver.api.copy_from(handles[0], &self.embedding);
            if operation.is_ok() && self.phase >= 3 {
                operation = context.driver.api.copy_from(handles[1], &self.streams);
            }
            if operation.is_ok() {
                operation = context.driver.api.launch_mmq_resident(f, 13, &mut reset);
            }
            for command in &mut self.commands {
                if operation.is_err() {
                    break;
                }
                operation = command.launch(context);
            }
            if operation.is_ok() {
                operation = context.driver.api.copy_to(handles[8], &mut statuses);
            }
            if operation.is_ok() && write_final {
                operation = context.driver.api.copy_to(handles[6], &mut final_staging);
            }
            let sync = context.driver.api.synchronize();
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.workspace.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                std::mem::forget((
                    reset,
                    self.commands,
                    self.embedding,
                    self.streams,
                    statuses,
                    final_staging,
                    values,
                    self.weights,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain MTP input drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let mut decoded = [0u32; 13];
        for (i, (out, bytes)) in decoded
            .iter_mut()
            .zip(statuses.as_chunks::<4>().0)
            .enumerate()
        {
            *out = u32::from_le_bytes(*bytes);
            let allowed = if QUANT.contains(&i) { 3 } else { 1 };
            if *out & !allowed != 0 || (i >= self.checks && *out != 0) {
                self.workspace.failed = true;
                self.workspace.context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("MTP input numeric witness"));
            }
        }
        let refusal = decoded
            .iter()
            .take(self.checks)
            .enumerate()
            .find(|(_, s)| **s != 0)
            .map(|(i, _)| {
                (
                    if QUANT.contains(&i) {
                        MtpInputRefusal::InvalidQ8Activation
                    } else {
                        MtpInputRefusal::NonFinite
                    },
                    STAGES[i],
                )
            });
        for (out, bytes) in values.iter_mut().zip(final_staging.as_chunks::<4>().0) {
            *out = f32::from_le_bytes(*bytes);
        }
        self.workspace.generation = generation;
        Ok(Drained {
            workspace: self.workspace,
            weights: self.weights,
            statuses: decoded,
            refusal,
            deferred: self.refusal,
            values: values.into_boxed_slice(),
            generation,
        })
    }
}
struct Drained<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    weights: Vec<&'lease DeviceBuffer<'lease>>,
    statuses: [u32; 13],
    refusal: Option<(MtpInputRefusal, &'static str)>,
    deferred: Option<Error>,
    values: Box<[f32]>,
    generation: u64,
}

impl MtpInputWorkspace<'_> {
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
impl Drop for MtpInputWorkspace<'_> {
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
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Common(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}
impl Command {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, grid, a) => api.launch_mmq_resident(*f, *grid, a),
            Self::Quant(f, grid, a) => api.launch_q8_quantize(*f, *grid, a),
            Self::Common(f, grid, a) => api.launch_projection(*f, *grid, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "mtp_input_workspace_gpu.rs"]
mod gpu;
