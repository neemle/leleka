//! Closed upload scheduling for the original BatchGrInject kernel.
//! Raw completed output is not a model, finite, row or publication certificate.
use super::{Arguments, Context, DeviceBuffer, Error, Operation, Result, combine, ffi, qwen_ffi, ranges_layout};

const ROW_BYTES: [usize; 4] = [40960, 10240, 16, 40960];
const RESERVE: usize = 128 * 1024 * 1024;
pub const GR_BATCH_INJECT_WORKSPACE_BYTES: usize = 553_056;

/// Only the three independently stored whole-buffer layouts are selectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrBatchInjectShape {
    T1,
    T2,
    T3,
}
impl GrBatchInjectShape {
    pub fn tokens(self) -> usize {
        match self {
            Self::T1 => 1,
            Self::T2 => 2,
            Self::T3 => 3,
        }
    }
    fn bank(self) -> usize {
        self.tokens() - 1
    }
}

/// The three host input streams of one injection: the streams, the blocks and the injects.
#[derive(Debug, Clone, Copy)]
pub struct GrInjectInputs<'a> {
    pub streams: &'a [f32],
    pub blocks: &'a [f32],
    pub injects: &'a [f32],
}

/// Twelve eager whole owners; exclusive `&mut self` is the operation lease.
pub struct GrBatchInjectWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [[Option<DeviceBuffer<'ctx>>; 4]; 3],
    module: Option<ffi::ModuleHandle>,
    kernel: Option<ffi::FunctionHandle>,
    failed: bool,
}
impl Context<'_> {
    pub fn gr_batch_inject_workspace(&self) -> Result<GrBatchInjectWorkspace<'_>> {
        GrBatchInjectWorkspace::new(self)
    }
}

// Identical layout derivation to batch_gr_preview::batch_layout for the one
// fixed InjectResidual operation. No caller-selected operation or raw ranges.
fn layout(shape: GrBatchInjectShape) -> Result<qwen_ffi::Layout> {
    let tokens = shape.tokens();
    let mut result = Operation::InjectResidual.layout();
    for bytes in result.bytes.iter_mut().take(result.count) {
        *bytes = bytes.checked_mul(tokens).ok_or(Error::InvalidQwenShape)?;
    }
    result.columns = result.columns.checked_mul(tokens as u32).ok_or(Error::InvalidQwenShape)?;
    result.grid_y = tokens as u32;
    Ok(result)
}
impl<'ctx> GrBatchInjectWorkspace<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::admit_budget(context)?;
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            module: None,
            kernel: None,
            failed: false,
        };
        let operation = owner.open();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    /// The context is live, the original module receipt valid, and the budget and free memory cover the whole
    /// workspace plus the reserve; nothing is allocated yet.
    fn admit_budget(context: &Context<'_>) -> Result<()> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        // Validate the SAME original module receipt before any allocation.
        qwen_ffi::gr_batch_preview_ptx()?;
        let required = GR_BATCH_INJECT_WORKSPACE_BYTES.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Allocates the twelve whole owners, loads the module and validates the T1 layout.
    fn open(&mut self) -> Result<()> {
        let context = self.context;
        for (bank, buffers) in self.buffers.iter_mut().enumerate() {
            for (slot, size) in ROW_BYTES.into_iter().enumerate() {
                buffers[slot] = Some(context.allocate(size * (bank + 1))?);
            }
        }
        let guard = context.enter()?;
        let load = self.load_kernel();
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        combine(load, pop)?;
        // Module overhead consumes real free memory; retain the full reserve.
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        self.handles(GrBatchInjectShape::T1)?;
        Ok(())
    }
    /// Loads the original module (kept in `self.module`) and resolves the inject kernel.
    fn load_kernel(&mut self) -> Result<()> {
        let api = &self.context.driver.api;
        let module = api.load_gr_batch_preview_module()?;
        self.module = Some(module);
        self.kernel = Some(api.qwen_function(module, Operation::InjectResidual)?);
        Ok(())
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().flatten().map(|buffer| buffer.bytes).sum()
    }
    fn handles(&self, shape: GrBatchInjectShape) -> Result<[ffi::BufferHandle; 9]> {
        if self.is_failed() || self.module.is_none() || self.kernel.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let owned = self.owned_ledger()?;
        let start = shape.bank() * 4;
        let mut handles = [owned[0].0; 9];
        let mut bytes = [0usize; 9];
        for i in 0..4 {
            (handles[i], bytes[i]) = owned[start + i];
        }
        ranges_layout(Operation::InjectResidual, layout(shape)?, handles, bytes, false)?;
        if self.context.allocated_bytes() > self.context.budget_bytes() {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// Validates every whole owner in bank order against this context, its size and every owner before it; a fixed
    /// stack ledger, no heap allocation.
    fn owned_ledger(&self) -> Result<[(ffi::BufferHandle, usize); 12]> {
        let first = self.buffers[0][0].as_ref().and_then(|b| b.handle).ok_or(Error::ContextPoisoned)?;
        let mut owned = [(first, 0usize); 12];
        let mut count = 0;
        for (bank, buffers) in self.buffers.iter().enumerate() {
            for (slot, buffer) in buffers.iter().enumerate() {
                let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
                let bytes = ROW_BYTES[slot] * (bank + 1);
                let handle = self.validate_owner(buffer, bytes)?;
                if owned.iter().take(count).any(|(prior, prior_bytes)| handle.overlaps(bytes, *prior, *prior_bytes)) {
                    return Err(Error::OutputAliasesInput);
                }
                owned[count] = (handle, bytes);
                count += 1;
            }
        }
        Ok(owned)
    }
    /// An owner of this context with exactly `bytes` and a valid extent.
    fn validate_owner(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, 4)?;
        Ok(handle)
    }
    /// Three initialized uploads and the original kernel share one completion.
    /// The full output is copied by the unchanged synchronized copy helper.
    /// Numeric overflow remains raw output; the runtime validates each real row.
    pub fn inject(
        &mut self,
        context: &Context<'_>,
        shape: GrBatchInjectShape,
        inputs: GrInjectInputs<'_>,
    ) -> Result<Box<[f32]>> {
        let GrInjectInputs { streams, blocks, injects } = inputs;
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        let handles = self.handles(shape)?;
        check_inputs(shape.tokens(), [streams, blocks, injects])?;
        // Fallible initialized staging is retained through every attempted command.
        let staging = stage_inputs(streams, blocks, injects)?;
        let mut arguments = Box::new(Arguments::with_layout(Operation::InjectResidual, layout(shape)?, handles, 0.));
        let kernel = self.kernel.ok_or(Error::ContextPoisoned)?;
        let (outcome, uncertain) = self.fenced(handles, &staging, kernel, &mut arguments)?;
        if uncertain {
            // close/Drop retains the real module and all charged device owners.
            std::mem::forget((staging, arguments));
        }
        outcome?;
        self.read_output(shape)
    }
    /// The three uploads and the kernel under one context entry and one completion: `(outcome, uncertain)`.
    fn fenced(
        &mut self,
        handles: [ffi::BufferHandle; 9],
        staging: &[Vec<u8>; 3],
        kernel: ffi::FunctionHandle,
        arguments: &mut Arguments,
    ) -> Result<(Result<()>, bool)> {
        let guard = self.context.enter()?;
        let commands = self.upload_and_launch(handles, staging, kernel, arguments);
        // Fence all attempted uploads/launches, including the first failed call.
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        let uncertain = sync.is_err() || pop.is_err();
        if uncertain {
            self.context.poison();
            self.context.retain_driver();
        }
        Ok((combine(combine(commands, sync), pop), uncertain))
    }
    /// The three initialized uploads, then (when all succeeded) the original kernel.
    fn upload_and_launch(
        &self,
        handles: [ffi::BufferHandle; 9],
        staging: &[Vec<u8>; 3],
        kernel: ffi::FunctionHandle,
        arguments: &mut Arguments,
    ) -> Result<()> {
        let mut commands = Ok(());
        for (handle, bytes) in handles.iter().zip(staging.iter()).take(3) {
            commands = self.context.driver.api.copy_from(*handle, bytes);
            if commands.is_err() {
                break;
            }
        }
        if commands.is_ok() {
            commands = self.context.driver.api.launch_qwen(kernel, Operation::InjectResidual, arguments);
        }
        commands
    }
    /// The full output, copied by the unchanged synchronized copy helper.
    fn read_output(&mut self, shape: GrBatchInjectShape) -> Result<Box<[f32]>> {
        let tokens = shape.tokens();
        let output = self.buffers[shape.bank()][3].as_ref().ok_or(Error::ContextPoisoned)?;
        let readback = match output.copy_to_owned(40960 * tokens) {
            Ok(bytes) => bytes,
            Err(error) => {
                if !matches!(error, Error::HostAllocation) {
                    self.failed = true;
                }
                return Err(error);
            }
        };
        let mut values = Vec::new();
        values.try_reserve_exact(10240 * tokens).map_err(|_| Error::HostAllocation)?;
        values.extend(readback.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)));
        Ok(values.into_boxed_slice())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernel = None;
        let mut result = Ok(());
        for buffer in self.buffers.iter_mut().flatten() {
            if let Some(buffer) = buffer.take() {
                result = combine(result, release_owner(self.context, buffer));
            }
        }
        if let Some(module) = self.module.take() {
            result = combine(result, release_module(self.context, module));
        }
        result
    }
}
/// Releases one owned buffer, or leaks it when the context is poisoned; a failed release poisons the context.
fn release_owner(context: &Context<'_>, buffer: DeviceBuffer<'_>) -> Result<()> {
    let release = if context.is_poisoned() {
        std::mem::forget(buffer);
        context.retain_driver();
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if release.is_err() {
        context.poison();
        context.retain_driver();
    }
    release
}
/// Unloads the module under the context; a failed unload poisons the context and keeps the driver loaded.
fn release_module(context: &Context<'_>, module: ffi::ModuleHandle) -> Result<()> {
    let release = if context.is_poisoned() {
        context.retain_driver();
        Err(Error::ContextPoisoned)
    } else {
        match context.enter() {
            Ok(guard) => combine(context.driver.api.unload(module), guard.finish()),
            Err(error) => Err(error),
        }
    };
    if release.is_err() {
        context.poison();
        context.retain_driver();
    }
    release
}
/// The three input slices have the lengths of `tokens` rows and are all finite.
fn check_inputs(tokens: usize, [streams, blocks, injects]: [&[f32]; 3]) -> Result<()> {
    if streams.len() != 10240 * tokens || blocks.len() != 2560 * tokens || injects.len() != 4 * tokens {
        return Err(Error::InvalidQwenShape);
    }
    if streams.iter().chain(blocks).chain(injects).any(|value| !value.is_finite()) {
        return Err(Error::InvalidDriverValue("GR batch injection finite input"));
    }
    Ok(())
}
impl Drop for GrBatchInjectWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
fn stage_inputs(streams: &[f32], blocks: &[f32], injects: &[f32]) -> Result<[Vec<u8>; 3]> {
    Ok([encode(streams)?, encode(blocks)?, encode(injects)?])
}
fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len() * 4).map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    Ok(bytes)
}

#[cfg(test)]
#[path = "gr_batch_inject_workspace_gpu.rs"]
mod gpu;
