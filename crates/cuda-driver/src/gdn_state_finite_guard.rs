//! Closed complete finite witness for the canonical GDN next-state allocation.
//! Reuses the pinned integer exponent scan; performs no floating-point arithmetic.
use super::{Context, DeviceBuffer, Error, Rc, Result, combine, ffi};

const STATE_BYTES: usize = 3_145_728;
const STATE_WORDS: u32 = 786_432;
const STATUS_BYTES: usize = 4;

/// Thread-confined guard owning one persistent helper module and four status bytes.
/// Create and charge it before lazy expert-cache growth. Module memory is implicit
/// CUDA memory, separate from the four bytes exposed by `allocated_bytes`.
pub struct GdnStateFiniteGuard<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}

impl Context<'_> {
    /// Construct a closed guard for the exact canonical 786,432-F32 GDN state.
    pub fn gdn_state_finite_guard(&self) -> Result<GdnStateFiniteGuard<'_>> {
        GdnStateFiniteGuard::new(self)
    }
}

impl<'ctx> GdnStateFiniteGuard<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(STATUS_BYTES).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, status: None, module: None, functions: None, failed: false };
        let result = owner.open();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    /// Allocates the status word and loads the helper module under the context; the restore failing poisons it.
    fn open(&mut self) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(STATUS_BYTES)?);
        let guard = context.enter()?;
        let load = self.load();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)
    }
    fn load(&mut self) -> Result<()> {
        // This existing loader validates the immutable asset digest/NUL.
        let api = &self.context.driver.api;
        let module = api.load_mmq_resident()?;
        self.module = Some(module);
        self.functions = Some([api.mmq_resident_function(module, 0)?, api.mmq_resident_function(module, 1)?]);
        Ok(())
    }

    /// Whether this guard refused or lost its owners (a failed guard is never reused).
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }

    /// Actual private status allocation; no state buffer is allocated here.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }

    /// Scan every next-state word. `false` is a completed numerical refusal;
    /// `Err` retains driver/admission errors, with CUDA uncertainty fenced.
    /// No capability asserting causal origin or committed state is minted here.
    pub fn check_next_state(&mut self, next: &DeviceBuffer<'_>) -> Result<bool> {
        let (functions, source, status) = self.admit_next(next)?;
        // Stable boxed ABI arguments and owned staging precede all CUDA work.
        let mut reset = ffi::MmqResidentArguments::zero(status, 1);
        let mut scan = ffi::MmqResidentArguments::finite(source, status, 0, STATE_WORDS, 0);
        let mut staging = Vec::new();
        staging.try_reserve_exact(STATUS_BYTES).map_err(|_| Error::HostAllocation)?;
        staging.resize(STATUS_BYTES, 0);
        let guard = self.context.enter()?;
        let operation = self.launch_scan(functions, status, (&mut reset, &mut scan), &mut staging);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Completion is uncertain: retain all actual argument/staging owners.
            // Context poison prevents state/status release or subsequent reuse.
            std::mem::forget((reset, scan, staging));
            return combine(combine(operation, sync), pop).map(|()| false);
        }
        combine(combine(operation, sync), pop)?;
        self.witness(&staging)
    }
    /// Admission of the owner state and status buffers; returns the two functions and the state and status handles.
    fn admit_next(
        &self,
        next: &DeviceBuffer<'_>,
    ) -> Result<([ffi::FunctionHandle; 2], ffi::BufferHandle, ffi::BufferHandle)> {
        let functions = self.admit_owner()?;
        let (source, status) = self.admit_buffers(next)?;
        Ok((functions, source, status))
    }
    /// The guard still owns a live context, its two functions and its module.
    fn admit_owner(&self) -> Result<[ffi::FunctionHandle; 2]> {
        if self.failed || self.context.is_poisoned() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let functions = self.functions.ok_or(Error::ContextPoisoned)?;
        if self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(functions)
    }
    /// The state and status buffers belong to the context, have the exact sizes and do not overlap.
    fn admit_buffers(&self, next: &DeviceBuffer<'_>) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let status_buffer = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, next.context) || !std::ptr::eq(self.context, status_buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if next.bytes != STATE_BYTES || status_buffer.bytes != STATUS_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        Self::admit_handles(next, status_buffer)
    }
    /// The state and status handles are live, span their extents and do not overlap.
    fn admit_handles(
        next: &DeviceBuffer<'_>,
        status_buffer: &DeviceBuffer<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let source = next.handle.ok_or(Error::ContextPoisoned)?;
        let status = status_buffer.handle.ok_or(Error::ContextPoisoned)?;
        source.validate_projection_extent(STATE_BYTES, 4)?;
        status.validate_projection_extent(STATUS_BYTES, 4)?;
        if source.overlaps(STATE_BYTES, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((source, status))
    }
    /// Zeroes the status word, scans the whole state and reads the word back.
    fn launch_scan(
        &self,
        functions: [ffi::FunctionHandle; 2],
        status: ffi::BufferHandle,
        arguments: (&mut ffi::MmqResidentArguments, &mut ffi::MmqResidentArguments),
        staging: &mut [u8],
    ) -> Result<()> {
        let api = &self.context.driver.api;
        let mut operation = api.launch_mmq_resident(functions[0], 1, arguments.0);
        if operation.is_ok() {
            operation = api.launch_mmq_resident(functions[1], STATE_WORDS, arguments.1);
        }
        if operation.is_ok() {
            operation = api.copy_to(status, staging);
        }
        operation
    }
    /// `true` for a clean scan, `false` for a completed numerical refusal; any other word fails the guard.
    fn witness(&mut self, staging: &[u8]) -> Result<bool> {
        match u32::from_le_bytes(staging.as_chunks::<4>().0[0]) {
            0 => Ok(true),
            1 => Ok(false),
            _ => {
                self.failed = true;
                Err(Error::InvalidDriverValue("GDN finite witness"))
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

impl Drop for GdnStateFiniteGuard<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
