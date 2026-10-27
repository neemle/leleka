//! Closed upload scheduling for the original BatchGrInject kernel.
//! Raw completed output is not a model, finite, row or publication certificate.
use super::*;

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
    result.columns = result
        .columns
        .checked_mul(tokens as u32)
        .ok_or(Error::InvalidQwenShape)?;
    result.grid_y = tokens as u32;
    Ok(result)
}
impl<'ctx> GrBatchInjectWorkspace<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        // Validate the SAME original module receipt before any allocation.
        qwen_ffi::gr_batch_preview_ptx()?;
        let required = GR_BATCH_INJECT_WORKSPACE_BYTES
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            buffers: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            module: None,
            kernel: None,
            failed: false,
        };
        let operation = (|| {
            for (bank, buffers) in owner.buffers.iter_mut().enumerate() {
                for (slot, size) in ROW_BYTES.into_iter().enumerate() {
                    buffers[slot] = Some(context.allocate(size * (bank + 1))?);
                }
            }
            let guard = context.enter()?;
            let load = (|| {
                let module = context.driver.api.load_gr_batch_preview_module()?;
                owner.module = Some(module);
                owner.kernel = Some(
                    context
                        .driver
                        .api
                        .qwen_function(module, Operation::InjectResidual)?,
                );
                Ok(())
            })();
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
            owner.handles(GrBatchInjectShape::T1)?;
            Ok(())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .flatten()
            .map(|buffer| buffer.bytes)
            .sum()
    }
    fn handles(&self, shape: GrBatchInjectShape) -> Result<[ffi::BufferHandle; 9]> {
        if self.is_failed() || self.module.is_none() || self.kernel.is_none() {
            return Err(Error::ContextPoisoned);
        }
        // Fixed stack ledger; no heap allocation in whole-owner validation.
        let first = self.buffers[0][0]
            .as_ref()
            .and_then(|b| b.handle)
            .ok_or(Error::ContextPoisoned)?;
        let mut owned = [(first, 0usize); 12];
        let mut count = 0;
        for (bank, buffers) in self.buffers.iter().enumerate() {
            for (slot, buffer) in buffers.iter().enumerate() {
                let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
                let bytes = ROW_BYTES[slot] * (bank + 1);
                if !std::ptr::eq(self.context, buffer.context) {
                    return Err(Error::ContextMismatch);
                }
                if buffer.bytes != bytes {
                    return Err(Error::InvalidQwenShape);
                }
                let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
                handle.validate_projection_extent(bytes, 4)?;
                if owned
                    .iter()
                    .take(count)
                    .any(|(prior, prior_bytes)| handle.overlaps(bytes, *prior, *prior_bytes))
                {
                    return Err(Error::OutputAliasesInput);
                }
                owned[count] = (handle, bytes);
                count += 1;
            }
        }
        let start = shape.bank() * 4;
        let mut handles = [first; 9];
        let mut bytes = [0usize; 9];
        for i in 0..4 {
            (handles[i], bytes[i]) = owned[start + i];
        }
        ranges_layout(
            Operation::InjectResidual,
            layout(shape)?,
            handles,
            bytes,
            false,
        )?;
        if self.context.allocated_bytes() > self.context.budget_bytes() {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    /// Three initialized uploads and the original kernel share one completion.
    /// The full output is copied by the unchanged synchronized copy helper.
    /// Numeric overflow remains raw output; the runtime validates each real row.
    pub fn inject(
        &mut self,
        context: &Context<'_>,
        shape: GrBatchInjectShape,
        streams: &[f32],
        blocks: &[f32],
        injects: &[f32],
    ) -> Result<Box<[f32]>> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        let handles = self.handles(shape)?;
        let tokens = shape.tokens();
        if streams.len() != 10240 * tokens
            || blocks.len() != 2560 * tokens
            || injects.len() != 4 * tokens
        {
            return Err(Error::InvalidQwenShape);
        }
        if streams
            .iter()
            .chain(blocks)
            .chain(injects)
            .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidDriverValue("GR batch injection finite input"));
        }
        // Fallible initialized staging is retained through every attempted command.
        let staging = [encode(streams)?, encode(blocks)?, encode(injects)?];
        let mut arguments = Box::new(Arguments::with_layout(
            Operation::InjectResidual,
            layout(shape)?,
            handles,
            0.,
        ));
        let kernel = self.kernel.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let mut commands = Ok(());
        for (handle, bytes) in handles.iter().zip(staging.iter()).take(3) {
            commands = self.context.driver.api.copy_from(*handle, bytes);
            if commands.is_err() {
                break;
            }
        }
        if commands.is_ok() {
            commands = self.context.driver.api.launch_qwen(
                kernel,
                Operation::InjectResidual,
                &mut arguments,
            );
        }
        // Fence all attempted uploads/launches, including the first failed call.
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            // close/Drop retains the real module and all charged device owners.
            std::mem::forget((staging, arguments));
        }
        combine(combine(commands, sync), pop)?;
        let output = self.buffers[shape.bank()][3]
            .as_ref()
            .ok_or(Error::ContextPoisoned)?;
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
        values
            .try_reserve_exact(10240 * tokens)
            .map_err(|_| Error::HostAllocation)?;
        values.extend(
            readback
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes)),
        );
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
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    self.context.retain_driver();
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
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
                    Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for GrBatchInjectWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len() * 4)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    Ok(bytes)
}

#[cfg(test)]
#[path = "gr_batch_inject_workspace_gpu.rs"]
mod gpu;
