//! Closed complete finite checks for genuine grouped routed stage outputs.
//! Reuses the pinned integer exponent scan; performs no floating-point arithmetic.
use super::{Context, DeviceBuffer, Error, Rc, Result, combine, ffi};
#[cfg(test)]
use super::Driver;

const STATUS_BYTES: usize = 4;

/// Closed stage extent; this enum certifies no producer, row, binding or epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedFiniteStage {
    Gate,
    Up,
    Hidden,
    Down,
}

impl RoutedFiniteStage {
    fn words(self, columns: usize) -> Result<u32> {
        if !(1..=64).contains(&columns) {
            return Err(Error::InvalidProjectionShape);
        }
        let width = match self {
            Self::Gate | Self::Up | Self::Hidden => 640usize,
            Self::Down => 2560usize,
        };
        let words = width.checked_mul(columns).ok_or(Error::InvalidProjectionShape)?;
        u32::try_from(words).map_err(|_| Error::InvalidProjectionShape)
    }
}

/// Thread-confined guard owning one persistent helper module and four status bytes.
/// Create and charge it before lazy expert-cache growth. Module memory is implicit
/// CUDA memory, separate from the four bytes exposed by `allocated_bytes`.
pub struct RoutedStageFiniteGuard<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}

impl Context<'_> {
    /// Construct a closed guard for complete grouped routed F32 outputs.
    /// Its four device bytes must be charged before lazy expert-cache growth.
    pub fn routed_stage_finite_guard(&self) -> Result<RoutedStageFiniteGuard<'_>> {
        RoutedStageFiniteGuard::new(self)
    }
}

impl<'ctx> RoutedStageFiniteGuard<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(STATUS_BYTES).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, status: None, module: None, functions: None, failed: false };
        if let Err(error) = owner.init() {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    fn init(&mut self) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(STATUS_BYTES)?);
        let guard = context.enter()?;
        let load = self.load_helper();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)
    }
    fn load_helper(&mut self) -> Result<()> {
        // This existing loader validates the immutable asset digest/NUL.
        let api = &self.context.driver.api;
        let module = api.load_mmq_resident()?;
        self.module = Some(module);
        self.functions = Some([api.mmq_resident_function(module, 0)?, api.mmq_resident_function(module, 1)?]);
        Ok(())
    }

    /// Actual private status allocation; no stage output is allocated here.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }

    /// Scan every word of this exact whole stage allocation. `false` means
    /// completed numerical nonfinite; `Err` retains admission/transport errors.
    /// The caller still authenticates actual producer, row and epoch separately.
    pub fn check_stage(
        &mut self,
        source_buffer: &DeviceBuffer<'_>,
        stage: RoutedFiniteStage,
        columns: usize,
    ) -> Result<bool> {
        let (words, bytes, functions) = self.stage_extent(stage, columns)?;
        let (source, status) = self.stage_handles(source_buffer, bytes)?;
        // Stable boxed ABI arguments and owned staging precede all CUDA work.
        let reset = ffi::MmqResidentArguments::zero(status, 1);
        let scan = ffi::MmqResidentArguments::finite(source, status, 0, words, 0);
        let mut staging = Vec::new();
        staging.try_reserve_exact(STATUS_BYTES).map_err(|_| Error::HostAllocation)?;
        staging.resize(STATUS_BYTES, 0);
        self.run_scan((functions, status, words), (reset, scan), staging)
    }
    /// The word count and byte size of the stage, once the guard is healthy and loaded.
    fn stage_extent(&self, stage: RoutedFiniteStage, columns: usize) -> Result<(u32, usize, [ffi::FunctionHandle; 2])> {
        if self.failed || self.context.is_poisoned() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let words = stage.words(columns)?;
        let bytes = (words as usize).checked_mul(4).ok_or(Error::InvalidProjectionShape)?;
        let functions = self.functions.ok_or(Error::ContextPoisoned)?;
        if self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok((words, bytes, functions))
    }
    /// The handles of the source and the status word, once both belong to the context, have their exact sizes and
    /// extents and do not overlap.
    fn stage_handles(
        &self,
        source_buffer: &DeviceBuffer<'_>,
        bytes: usize,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let status_buffer = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        self.check_stage_buffers(source_buffer, status_buffer, bytes)?;
        let source = source_buffer.handle.ok_or(Error::ContextPoisoned)?;
        let status = status_buffer.handle.ok_or(Error::ContextPoisoned)?;
        source.validate_projection_extent(bytes, 4)?;
        status.validate_projection_extent(STATUS_BYTES, 4)?;
        if source.overlaps(bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((source, status))
    }
    fn check_stage_buffers(
        &self,
        source_buffer: &DeviceBuffer<'_>,
        status_buffer: &DeviceBuffer<'_>,
        bytes: usize,
    ) -> Result<()> {
        if !std::ptr::eq(self.context, source_buffer.context) || !std::ptr::eq(self.context, status_buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if source_buffer.bytes != bytes || status_buffer.bytes != STATUS_BYTES {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    /// Reset the status, scan the stage and read the status back, then drain.
    fn run_scan(
        &mut self,
        (functions, status, words): ([ffi::FunctionHandle; 2], ffi::BufferHandle, u32),
        (mut reset, mut scan): (ffi::MmqResidentArguments, ffi::MmqResidentArguments),
        mut staging: Vec<u8>,
    ) -> Result<bool> {
        let guard = self.context.enter()?;
        let mut operation = self.context.driver.api.launch_mmq_resident(functions[0], 1, &mut reset);
        if operation.is_ok() {
            operation = self.context.driver.api.launch_mmq_resident(functions[1], words, &mut scan);
        }
        if operation.is_ok() {
            operation = self.context.driver.api.copy_to(status, &mut staging);
        }
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Completion is uncertain: retain all actual argument/staging owners.
            // Context poison prevents source/status release or subsequent reuse.
            std::mem::forget((reset, scan, staging));
            return combine(combine(operation, sync), pop).map(|()| false);
        }
        combine(combine(operation, sync), pop)?;
        self.status_witness(&staging)
    }
    /// The status word: 0 finite, 1 nonfinite; any other value fails the guard.
    fn status_witness(&mut self, staging: &[u8]) -> Result<bool> {
        match u32::from_le_bytes(staging.as_chunks::<4>().0[0]) {
            0 => Ok(true),
            1 => Ok(false),
            _ => {
                self.failed = true;
                Err(Error::InvalidDriverValue("routed stage finite witness"))
            }
        }
    }

    /// Attempt both owned releases and preserve their fixed error order.
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let status_result = self.status.take().map_or(Ok(()), |status| {
            if self.context.is_poisoned() {
                std::mem::forget(status);
                Err(Error::ContextPoisoned)
            } else {
                status.release()
            }
        });
        if status_result.is_err() {
            self.context.poisoned.set(true);
        }
        let module_result = self.module.take().map_or(Ok(()), |module| match self.context.enter() {
            Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
            Err(error) => Err(error),
        });
        if module_result.is_err() {
            self.context.poisoned.set(true);
            // Keep the driver ABI loaded while an uncertain module can exist.
            std::mem::forget(Rc::clone(&self.context.driver.api));
        }
        combine(status_result, module_result)
    }
}

impl Drop for RoutedStageFiniteGuard<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "routed_stage_finite_guard_gpu.rs"]
mod gpu;
