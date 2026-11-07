//! Moved out of the parent module by STRA-338: fn bringup_trace_enabled, impl PromptSyncTrace, impl
//! Drop_for_PromptSyncTrace, impl Error, impl fmt_Display_for, impl std_error_Error ....

#[allow(unused_imports)]
use super::*;

/// Bring-up tracing: `LELEKA_BRINGUP_TRACE` set (any value) enables the `DBG`/`PROBE` diagnostics on stderr.
/// Off by default so production serving prints nothing extra.
pub(crate) fn bringup_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_BRINGUP_TRACE").is_some())
}
impl PromptSyncTrace {
    pub fn enter() -> Self {
        #[cfg(windows)]
        libc::cuda_trace_set_sync(true);
        Self(())
    }
}
impl Drop for PromptSyncTrace {
    fn drop(&mut self) {
        #[cfg(windows)]
        libc::cuda_trace_set_sync(false);
    }
}

impl Error {
    pub(super) fn environment_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::Disabled => "CUDA Driver feature is disabled",
            Self::UnsupportedPlatform => "CUDA Driver requires Linux with 64-bit pointers",
            Self::LibraryUnavailable => "cannot load libcuda.so.1",
            Self::InvalidOrdinal => "device ordinal must be nonnegative",
            Self::HostAllocation => "cannot allocate owned host staging memory",
            Self::ContextPoisoned => "context is poisoned after uncertain completion or restoration",
            Self::UnexpectedContext => "CUDA pop returned a different context",
            _ => return None,
        })
    }
    pub(super) fn validation_message(&self) -> Option<&'static str> {
        self.shape_message().or_else(|| self.operand_message())
    }
    fn shape_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::ContextMismatch => "buffers must belong to this exact context",
            Self::InvalidVectorShape => "vector shape must be nonempty f32 bytes with a bounded u32 count/grid",
            Self::InvalidMatvecShape => "matvec requires exact nonempty bounded row-major f32 shapes",
            Self::InvalidQ5KProjectionShape => "Q5_K projection requires exact bounded row-major single-column shapes",
            Self::InvalidQ6KProjectionShape => "Q6_K projection requires exact bounded row-major single-column shapes",
            Self::UnsupportedProjection => "projection format is not integrated",
            Self::UnsupportedQwenOperation => "Qwen operation has no qualified fixed asset",
            Self::InvalidQwenShape => "Qwen operation requires its exact pinned topology and byte layout",
            _ => return None,
        })
    }
    fn operand_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::InvalidBf16ProjectionShape => "BF16 projection requires exact bounded rows and positive even columns",
            Self::InvalidProjectionShape => "projection requires exact bounded packed single-column shapes",
            Self::InvalidQ8Activation => "activation cannot be represented by native Q8_1",
            Self::NonFiniteMmqOutput(_) => "MMQ produced a nonfinite stage output",
            Self::OutputAliasesInput => "output must not alias an input",
            Self::InvalidSize => "byte size must be nonzero and fit isize",
            Self::BudgetExceeded => "allocation exceeds context byte budget",
            _ => return None,
        })
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = self.environment_message().or_else(|| self.validation_message()) {
            return f.write_str(message);
        }
        self.fmt_dynamic(f)
    }
}
impl Error {
    fn fmt_dynamic(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(symbol) => write!(f, "missing CUDA Driver symbol {symbol}"),
            Self::InvalidDriverValue(operation) => {
                write!(f, "{operation} returned an invalid handle on success")
            }
            Self::Driver { operation, code } => {
                write!(f, "{operation} failed with CUDA code {code}")
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "byte shape mismatch: expected {expected}, got {actual}")
            }
            Self::GraphOutOfMemory { window: 0 } => f.write_str(
                "the verifier commit graph did not fit in device memory \
                 (cuGraphInstantiateWithFlags: out of memory)",
            ),
            Self::GraphOutOfMemory { window } => write!(
                f,
                "the verifier window graph T={window} did not fit in device memory \
                 (cuGraphInstantiateWithFlags: out of memory)"
            ),
            Self::Multiple { primary, secondary } => {
                write!(f, "{primary}; subsequent error: {secondary}")
            }
            _ => unreachable!("static errors have a message"),
        }
    }
}
impl std::error::Error for Error {}

pub(super) fn combine<T>(primary: Result<T>, secondary: Result<()>) -> Result<T> {
    match (primary, secondary) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(primary), Err(secondary)) => {
            Err(Error::Multiple { primary: Box::new(primary), secondary: Box::new(secondary) })
        }
    }
}
pub(super) fn valid_size(bytes: usize) -> Result<()> {
    if bytes == 0 || bytes > isize::MAX as usize { Err(Error::InvalidSize) } else { Ok(()) }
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
        Ok(Device { driver: self, handle: self.api.device(ordinal)?, ordinal })
    }
}
impl<'driver> Device<'driver> {
    pub fn create_context(&self, byte_budget: usize) -> Result<Context<'driver>> {
        valid_size(byte_budget)?;
        let api = &self.driver.api;
        let handle = api.create(self.handle)?;
        let restore =
            api.pop().and_then(|popped| if popped == handle { Ok(()) } else { Err(Error::UnexpectedContext) });
        if let Err(error) = restore {
            let cleanup = api.destroy(handle);
            if cleanup.is_err() {
                // The driver may still own a live context; keep its ABI loaded.
                std::mem::forget(Rc::clone(api));
            }
            return combine(Err(error), cleanup);
        }
        Ok(Context::fresh(self.driver, handle, self.ordinal, byte_budget))
    }
}
impl<'driver> Context<'driver> {
    pub(super) fn fresh(driver: &'driver Driver, handle: ffi::ContextHandle, ordinal: i32, budget: usize) -> Self {
        Context {
            driver,
            handle: Some(handle),
            ordinal,
            budget,
            allocated: Cell::new(0),
            poisoned: PoisonCell::new(false),
            vector_add_kernel: Cell::new(None),
            matvec_kernel: Cell::new(None),
            q5_k_kernel: Cell::new(None),
            q6_k_kernel: Cell::new(None),
            common_quantizer: Cell::new(None),
            grouped_iq3: Cell::new(None),
            grouped_iq2: Cell::new(None),
            grouped_iq3_s: Cell::new(None),
            grouped_iq4_xs: Cell::new(None),
            grouped_iq3_s_nc4: Cell::new(None),
            grouped_iq4_xs_nc4: Cell::new(None),
            grouped_swiglu: Cell::new(None),
            grouped_down_iq4: Cell::new(None),
            grouped_down_q2: Cell::new(None),
            gr_read_guard_kernel: Cell::new(None),
            projection_kernels: std::array::from_fn(|_| Cell::new(None)),
            qwen_kernels: qwen_dispatch::Cache::new(),
            kar_levels: Cell::new(None),
            experimental: std::array::from_fn(|_| Cell::new(None)),
            window_modules: RefCell::new(Vec::new()),
            deferred_frees: RefCell::new(Vec::new()),
        }
    }
}
impl PoisonCell {
    pub(crate) fn new(v: bool) -> Self {
        Self(Cell::new(v))
    }
    pub(crate) fn get(&self) -> bool {
        self.0.get()
    }
    pub(crate) fn set(&self, v: bool) {
        if v && !self.0.get() && std::env::var_os("LELEKA_TRACE_POISON").is_some() {
            crate::bringup_trace!(
                "DBG context poisoned here:
{}",
                std::backtrace::Backtrace::force_capture()
            );
        }
        self.0.set(v);
    }
}
impl RoutedGateUpQ8<'_> {
    /// Consume the owner and report its one scratch release attempt.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
    pub(super) fn release(&mut self) -> Result<()> {
        let Some(scratch) = self.scratch.take() else {
            return Ok(());
        };
        if scratch.context.poisoned.get() {
            // Unknown work retains the allocation and charge until containment
            // by context destruction; no free against an uncertain context.
            std::mem::forget(scratch);
            return Err(Error::ContextPoisoned);
        }
        scratch.release()
    }
}
impl Drop for RoutedGateUpQ8<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
