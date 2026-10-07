//! Opt-in CUDA Driver context and bounded byte buffers, without inference.
//!
//! Enable `cuda-driver` and explicitly call [`Driver::load`] on Linux 64-bit.
//! Resources are confined to their creating thread and borrow their owners.
//! Copies stage owned bytes and synchronize before publishing host output.
//! A failed synchronization poisons the context and intentionally leaks the
//! bounded staging allocation: completion cannot safely be inferred from an
//! error, including a subsequent context-destruction result.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::{cell::Cell, fmt, marker::PhantomData, rc::Rc};

#[allow(unsafe_code)]
mod ffi;

/// Errors retain CUDA operation names/codes and any subsequent cleanup errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Disabled,
    UnsupportedPlatform,
    LibraryUnavailable,
    MissingSymbol(&'static str),
    InvalidDriverValue(&'static str),
    Driver {
        operation: &'static str,
        code: i32,
    },
    ContextMismatch,
    InvalidVectorShape,
    OutputAliasesInput,
    InvalidOrdinal,
    InvalidSize,
    BudgetExceeded,
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },
    HostAllocation,
    ContextPoisoned,
    UnexpectedContext,
    Multiple {
        primary: Box<Error>,
        secondary: Box<Error>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => f.write_str("CUDA Driver feature is disabled"),
            Self::UnsupportedPlatform => {
                f.write_str("CUDA Driver requires Linux with 64-bit pointers")
            }
            Self::LibraryUnavailable => f.write_str("cannot load libcuda.so.1"),
            Self::MissingSymbol(symbol) => write!(f, "missing CUDA Driver symbol {symbol}"),
            Self::InvalidDriverValue(operation) => {
                write!(f, "{operation} returned an invalid handle on success")
            }
            Self::Driver { operation, code } => {
                write!(f, "{operation} failed with CUDA code {code}")
            }
            Self::ContextMismatch => {
                f.write_str("vector buffers must belong to this exact context")
            }
            Self::InvalidVectorShape => {
                f.write_str("vector shape must be nonempty f32 bytes with a bounded u32 count/grid")
            }
            Self::OutputAliasesInput => f.write_str("vector output must not alias an input"),
            Self::InvalidOrdinal => f.write_str("device ordinal must be nonnegative"),
            Self::InvalidSize => f.write_str("byte size must be nonzero and fit isize"),
            Self::BudgetExceeded => f.write_str("allocation exceeds context byte budget"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "byte shape mismatch: expected {expected}, got {actual}")
            }
            Self::HostAllocation => f.write_str("cannot allocate owned host staging memory"),
            Self::ContextPoisoned => {
                f.write_str("context is poisoned after uncertain completion or restoration")
            }
            Self::UnexpectedContext => f.write_str("CUDA pop returned a different context"),
            Self::Multiple { primary, secondary } => {
                write!(f, "{primary}; subsequent error: {secondary}")
            }
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn combine<T>(primary: Result<T>, secondary: Result<()>) -> Result<T> {
    match (primary, secondary) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(primary), Err(secondary)) => Err(Error::Multiple {
            primary: Box::new(primary),
            secondary: Box::new(secondary),
        }),
    }
}
fn valid_size(bytes: usize) -> Result<()> {
    if bytes == 0 || bytes > isize::MAX as usize {
        Err(Error::InvalidSize)
    } else {
        Ok(())
    }
}

/// A loaded fixed ABI. No resources can be sent or shared between threads.
pub struct Driver {
    api: Rc<ffi::Api>,
    version: i32,
}
impl Driver {
    /// Resolve the entire fixed ABI before initializing CUDA.
    pub fn load() -> Result<Self> {
        let api = Rc::new(ffi::Api::load()?);
        api.init()?;
        let version = api.version()?;
        Ok(Self { api, version })
    }
    pub fn version(&self) -> i32 {
        self.version
    }
    pub fn device(&self, ordinal: i32) -> Result<Device<'_>> {
        if ordinal < 0 {
            return Err(Error::InvalidOrdinal);
        }
        Ok(Device {
            driver: self,
            handle: self.api.device(ordinal)?,
        })
    }
}

/// A device selected through its owner driver, without a public raw handle.
pub struct Device<'driver> {
    driver: &'driver Driver,
    handle: i32,
}
impl<'driver> Device<'driver> {
    pub fn create_context(&self, byte_budget: usize) -> Result<Context<'driver>> {
        valid_size(byte_budget)?;
        let api = &self.driver.api;
        let handle = api.create(self.handle)?;
        let restore = api.pop().and_then(|popped| {
            if popped == handle {
                Ok(())
            } else {
                Err(Error::UnexpectedContext)
            }
        });
        if let Err(error) = restore {
            let cleanup = api.destroy(handle);
            if cleanup.is_err() {
                // The driver may still own a live context; keep its ABI loaded.
                std::mem::forget(Rc::clone(api));
            }
            return combine(Err(error), cleanup);
        }
        Ok(Context {
            driver: self.driver,
            handle: Some(handle),
            budget: byte_budget,
            allocated: Cell::new(0),
            poisoned: Cell::new(false),
            kernel: Cell::new(None),
        })
    }
}

/// A private context with a budget for actual live allocations.
pub struct Context<'driver> {
    driver: &'driver Driver,
    handle: Option<ffi::ContextHandle>,
    budget: usize,
    allocated: Cell<usize>,
    poisoned: Cell<bool>,
    kernel: Cell<Option<FixedKernel>>,
}
#[derive(Clone, Copy)]
struct FixedKernel {
    module: ffi::ModuleHandle,
    function: ffi::FunctionHandle,
}

// Wider integer arithmetic also covers the final partial block at u32::MAX.
fn vector_shape(bytes: usize) -> Result<(u32, u32)> {
    if valid_size(bytes).is_err() || !bytes.is_multiple_of(4) {
        return Err(Error::InvalidVectorShape);
    }
    let count = u32::try_from(bytes / 4).map_err(|_| Error::InvalidVectorShape)?;
    let grid = u64::from(count)
        .checked_add(127)
        .ok_or(Error::InvalidVectorShape)?
        / 128;
    if grid == 0 || grid > i32::MAX as u64 {
        return Err(Error::InvalidVectorShape);
    }
    Ok((
        count,
        u32::try_from(grid).map_err(|_| Error::InvalidVectorShape)?,
    ))
}
impl Context<'_> {
    pub fn budget_bytes(&self) -> usize {
        self.budget
    }
    /// Failed frees remain charged until context destruction.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated.get()
    }
    fn enter(&self) -> Result<CurrentGuard<'_, '_>> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let handle = self.handle.ok_or(Error::ContextPoisoned)?;
        self.driver.api.push(handle)?;
        Ok(CurrentGuard {
            context: self,
            active: true,
        })
    }
    pub fn allocate(&self, bytes: usize) -> Result<DeviceBuffer<'_>> {
        valid_size(bytes)?;
        let total = self
            .allocated
            .get()
            .checked_add(bytes)
            .ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }
        let guard = self.enter()?;
        let allocation = self.driver.api.allocate(bytes);
        if allocation.is_ok() {
            self.allocated.set(total);
        }
        // A successful allocation whose pop fails stays charged. The poisoned
        // context owns that allocation until destruction, so no unguarded free.
        let handle = combine(allocation, guard.finish())?;
        Ok(DeviceBuffer {
            context: self,
            handle: Some(handle),
            bytes,
            _thread: PhantomData,
        })
    }
    pub fn synchronize(&self) -> Result<()> {
        let guard = self.enter()?;
        let sync = self.driver.api.synchronize();
        if sync.is_err() {
            self.poisoned.set(true);
        }
        combine(sync, guard.finish())
    }
    /// Add two exact f32 byte vectors with the fixed trusted kernel. The
    /// output is usable as a computed vector only after a successful return.
    pub fn vector_add_f32(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, a.context)
            || !std::ptr::eq(self, b.context)
            || !std::ptr::eq(self, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        let (count, grid) = vector_shape(a.bytes)?;
        if a.bytes != b.bytes || a.bytes != output.bytes {
            return Err(Error::InvalidVectorShape);
        }
        let a_handle = a.handle.ok_or(Error::ContextPoisoned)?;
        let b_handle = b.handle.ok_or(Error::ContextPoisoned)?;
        let out_handle = output.handle.ok_or(Error::ContextPoisoned)?;
        if a_handle == out_handle || b_handle == out_handle {
            return Err(Error::OutputAliasesInput);
        }
        // Establish the owned parameter addresses after their stable heap
        // placement, before any native mutation. No caller host data is used.
        let mut arguments = ffi::LaunchArguments::new(a_handle, b_handle, out_handle, count);
        let guard = self.enter()?;
        let kernel = match self.fixed_kernel() {
            Ok(kernel) => kernel,
            Err(error) => return combine(Err(error), guard.finish()),
        };
        let launch = self
            .driver
            .api
            .launch(kernel.function, grid, &mut arguments);
        // A launch error can describe earlier asynchronous work. Synchronize
        // after EVERY attempted launch; preserve launch/sync/pop error order.
        let sync = self.driver.api.synchronize();
        if sync.is_err() {
            self.poisoned.set(true);
            // Both boxed scalars and their pointer table may still be read.
            // One poisoned context admits no further launch or explicit frees.
            std::mem::forget(arguments);
        }
        combine(combine(launch, sync), guard.finish())
    }
    fn fixed_kernel(&self) -> Result<FixedKernel> {
        if let Some(kernel) = self.kernel.get() {
            return Ok(kernel);
        }
        let module = self.driver.api.load_fixed_module()?;
        match self.driver.api.fixed_function(module) {
            Ok(function) => {
                let kernel = FixedKernel { module, function };
                self.kernel.set(Some(kernel));
                Ok(kernel)
            }
            Err(error) => {
                // Local usable handle consumed by this single unload attempt;
                // no cache publishes a partial module or retries failed unload.
                let cleanup = self.driver.api.unload(module);
                if cleanup.is_err() {
                    self.poisoned.set(true);
                }
                combine(Err(error), cleanup)
            }
        }
    }
    fn unload_kernel(&self) -> Result<()> {
        // Consume BEFORE attempting unload; even an error can invalidate it.
        let Some(kernel) = self.kernel.take() else {
            return Ok(());
        };
        if self.poisoned.get() {
            return Ok(());
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let unload = self.driver.api.unload(kernel.module);
        if unload.is_err() {
            self.poisoned.set(true);
        }
        combine(unload, guard.finish())
    }
    /// Consume the context and report destruction failure. Borrows prevent
    /// closing a context while a device buffer can still be used.
    pub fn close(mut self) -> Result<()> {
        self.destroy()
    }
    fn destroy(&mut self) -> Result<()> {
        let unload = self.unload_kernel();
        if let Some(handle) = self.handle.take() {
            // cuCtxDestroy accepts an owned non-current context. Pushing here
            // would add a stack entry for a handle invalidated by destruction.
            let result = self.driver.api.destroy(handle);
            if result.is_err() {
                std::mem::forget(Rc::clone(&self.driver.api));
            }
            if result.is_ok() {
                self.allocated.set(0);
            }
            combine(unload, result)
        } else {
            unload
        }
    }
}
impl Drop for Context<'_> {
    fn drop(&mut self) {
        let _ = self.destroy();
    }
}

/// Push/pop balance with fallible explicit finish and nonpanicking fallback.
struct CurrentGuard<'context, 'driver> {
    context: &'context Context<'driver>,
    active: bool,
}
impl CurrentGuard<'_, '_> {
    fn finish(mut self) -> Result<()> {
        self.restore()
    }
    fn restore(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let result = self.context.driver.api.pop().and_then(|popped| {
            if Some(popped) == self.context.handle {
                Ok(())
            } else {
                Err(Error::UnexpectedContext)
            }
        });
        if result.is_err() {
            self.context.poisoned.set(true);
        }
        result
    }
}
impl Drop for CurrentGuard<'_, '_> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// An exact nonempty byte allocation borrowing its owning context.
pub struct DeviceBuffer<'context> {
    context: &'context Context<'context>,
    handle: Option<ffi::BufferHandle>,
    bytes: usize,
    _thread: PhantomData<Rc<()>>,
}
impl DeviceBuffer<'_> {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    fn staging(&self, actual: usize) -> Result<Vec<u8>> {
        if actual != self.bytes {
            return Err(Error::ShapeMismatch {
                expected: self.bytes,
                actual,
            });
        }
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let mut staging = Vec::new();
        staging
            .try_reserve_exact(self.bytes)
            .map_err(|_| Error::HostAllocation)?;
        staging.resize(self.bytes, 0);
        Ok(staging)
    }
    pub fn copy_from(&mut self, input: &[u8]) -> Result<()> {
        let mut staging = self.staging(input.len())?;
        staging.copy_from_slice(input);
        self.copy_staged(staging, false).map(|_| ())
    }
    pub fn copy_to(&self, output: &mut [u8]) -> Result<()> {
        let staging = self.staging(output.len())?;
        let staging = self.copy_staged(staging, true)?;
        output.copy_from_slice(&staging);
        Ok(())
    }
    fn copy_staged(&self, mut staging: Vec<u8>, to_host: bool) -> Result<Vec<u8>> {
        let handle = self.handle.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let copy = if to_host {
            self.context.driver.api.copy_to(handle, &mut staging)
        } else {
            self.context.driver.api.copy_from(handle, &staging)
        };
        // Even copy errors can report earlier asynchronous work. Synchronize
        // on every attempted copy before considering the staging reclaimable.
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.context.poisoned.set(true);
            // CUDA may still reference these owned host bytes. A poisoned
            // context admits no further copy, limiting this leak to one buffer
            // (at most its context budget), regardless of caller lifetimes.
            std::mem::forget(staging);
            return combine(combine(copy, sync), guard.finish()).map(|()| Vec::new());
        }
        combine(copy, guard.finish())?;
        Ok(staging)
    }
    pub fn release(mut self) -> Result<()> {
        self.free()
    }
    fn free(&mut self) -> Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        let guard = self.context.enter()?;
        let free = self.context.driver.api.free(handle);
        if free.is_ok() {
            self.context
                .allocated
                .set(self.context.allocated.get() - self.bytes);
        }
        combine(free, guard.finish())
    }
}
impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.free();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_and_error_composition() {
        assert_eq!(valid_size(0), Err(Error::InvalidSize));
        assert_eq!(valid_size(usize::MAX), Err(Error::InvalidSize));
        assert_eq!(valid_size(1), Ok(()));
        assert_eq!(
            combine::<()>(Err(Error::InvalidSize), Err(Error::UnexpectedContext)),
            Err(Error::Multiple {
                primary: Box::new(Error::InvalidSize),
                secondary: Box::new(Error::UnexpectedContext)
            })
        );
    }
    #[test]
    fn vector_count_geometry_boundaries() {
        for bytes in [0, 1, 3, 5, usize::MAX] {
            assert!(vector_shape(bytes).is_err());
        }
        for n in [1u32, 127, 128, 129, 1025, u32::MAX] {
            let bytes = usize::try_from(u64::from(n) * 4).unwrap();
            assert_eq!(
                vector_shape(bytes),
                Ok((n, u32::try_from(u64::from(n).div_ceil(128)).unwrap()))
            );
        }
        assert!(vector_shape((u32::MAX as usize + 1) * 4).is_err());
    }
    #[cfg(not(feature = "cuda-driver"))]
    #[test]
    fn default_load_rejects_before_driver_use() {
        assert!(matches!(Driver::load(), Err(Error::Disabled)));
    }
    #[cfg(all(
        feature = "cuda-driver",
        not(all(target_os = "linux", target_pointer_width = "64"))
    ))]
    #[test]
    fn unsupported_load_rejects_before_driver_use() {
        assert!(matches!(Driver::load(), Err(Error::UnsupportedPlatform)));
    }
}
