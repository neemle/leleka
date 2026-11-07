//! Moved out of the parent module by STRA-338: PromptSyncTrace, Error, Result, Bf16ProjectionShape, Driver, Device ....

#[allow(unused_imports)]
use super::*;

/// Bring-up: with `LELEKA_BRINGUP_TRACE` and `LELEKA_CUDA_TRACE_SYNC` set (Windows), every kernel launched while a
/// guard is alive is followed by a `cuStreamSynchronize`, so a device fault is named by the launch that caused it (the
/// non-blocking replacement of `CUDA_LAUNCH_BLOCKING`, scoped to the prompt forward because the decode windows would
/// deadlock). Elsewhere the guard does nothing.
pub struct PromptSyncTrace(pub(super) ());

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
    InvalidMatvecShape,
    InvalidQ5KProjectionShape,
    InvalidQ6KProjectionShape,
    InvalidQ8Activation,
    NonFiniteMmqOutput(&'static str),
    UnsupportedProjection,
    UnsupportedQwenOperation,
    InvalidQwenShape,
    InvalidBf16ProjectionShape,
    InvalidProjectionShape,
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
    /// A verifier graph did not fit in device memory when it was instantiated (upstream a8c1d4b7). The context is
    /// intact and the verifier holds the windows recorded before it: `window` is the T of the window graph that did not
    /// fit, 0 for the commit graph (recorded after every window). A caller can record again with fewer windows.
    GraphOutOfMemory {
        window: usize,
    },
    Multiple {
        primary: Box<Error>,
        secondary: Box<Error>,
    },
}
pub type Result<T> = std::result::Result<T, Error>;

/// Exact whole row-major BF16 matrix and one unchanged F32 input vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16ProjectionShape {
    pub rows: usize,
    pub columns: usize,
}

/// A loaded fixed ABI. No resources can be sent or shared between threads.
pub struct Driver {
    pub(super) api: Rc<ffi::Api>,
    pub(super) version: i32,
}

/// A device selected through its owner driver, without a public raw handle.
pub struct Device<'driver> {
    pub(super) driver: &'driver Driver,
    pub(super) handle: i32,
    pub(super) ordinal: i32,
}

/// A private context with a budget for actual live allocations.

/// Bring-up diagnostic: a `Cell<bool>` that prints the stack of the first `set(true)` when LELEKA_TRACE_POISON is set.
pub(crate) struct PoisonCell(pub(super) Cell<bool>);

pub struct Context<'driver> {
    pub(super) driver: &'driver Driver,
    pub(super) handle: Option<ffi::ContextHandle>,
    /// Ordinal given to `Driver::device`: the `cudaGetDevice` answer for work
    /// issued under this context (MtpDrafter records it at load).
    pub(super) ordinal: i32,
    pub(super) budget: usize,
    pub(super) allocated: Cell<usize>,
    pub(super) poisoned: PoisonCell,
    pub(super) vector_add_kernel: Cell<Option<FixedKernel>>,
    pub(super) matvec_kernel: Cell<Option<FixedKernel>>,
    pub(super) q5_k_kernel: Cell<Option<FixedPairKernels>>,
    pub(super) q6_k_kernel: Cell<Option<FixedPairKernels>>,
    pub(super) common_quantizer: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq3: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq2: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq3_s: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq4_xs: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq3_s_nc4: Cell<Option<FixedKernel>>,
    pub(super) grouped_iq4_xs_nc4: Cell<Option<FixedKernel>>,
    pub(super) grouped_swiglu: Cell<Option<FixedKernel>>,
    pub(super) grouped_down_iq4: Cell<Option<FixedKernel>>,
    pub(super) grouped_down_q2: Cell<Option<FixedKernel>>,
    pub(super) gr_read_guard_kernel: Cell<Option<FixedKernel>>,
    pub(super) projection_kernels: [Cell<Option<ProjectionKernels>>; 8],
    pub(super) qwen_kernels: qwen_dispatch::Cache,
    pub(super) kar_levels: Cell<Option<kar_decode_levels::KarLevelsKernels>>,
    pub(super) experimental: [Cell<Option<experimental::LoadedProgram>>; 6],
    /// Sealed verify-window modules loaded under this context, shared by every verifier bank created later
    /// (the serve path assembles one per request) and unloaded with the context.
    pub(super) window_modules: RefCell<Vec<(&'static str, Rc<original_verify::abi::Module>, Vec<&'static str>)>>,
    /// Buffers released while a prompt chunk's expert copies are in flight (cuMemFree synchronizes the whole
    /// device and would wait for every queued copy): freed by `flush_deferred_frees`. They stay charged.
    pub(super) deferred_frees: RefCell<Vec<(ffi::BufferHandle, usize)>>,
}
#[derive(Clone, Copy)]
pub(super) struct FixedKernel {
    pub(super) module: ffi::ModuleHandle,
    pub(super) function: ffi::FunctionHandle,
}
#[derive(Clone, Copy)]
pub(super) struct FixedPairKernels {
    pub(super) module: ffi::ModuleHandle,
    pub(super) quantize: ffi::FunctionHandle,
    pub(super) project: ffi::FunctionHandle,
}

// Closed selector: callers cannot choose executable bytes, names or geometry.
#[derive(Clone, Copy)]
pub(super) enum FixedOperation {
    VectorAdd,
    GrReadFinite,
    Matvec,
    Q5K,
    Q5KQuantize,
    Q5KProject,
    Q6K,
    Q6KQuantize,
    Q6KProject,
    CommonQuantize,
    GroupedIq3,
    GroupedIq2,
    GroupedIq3S,
    GroupedIq4Xs,
    GroupedIq3SNc4,
    GroupedIq4XsNc4,
    GroupedSwiglu,
    GroupedDownIq4,
    GroupedDownQ2,
    Projection(ProjectionKind),
}

/// Closed ordinary packed matrix formats. No raw executable selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // Canonical format spellings are the fixed public ABI.
pub enum DenseFormat {
    Q8_0,
    Q4_K,
    IQ4_NL,
    IQ4_XS,
}
/// Closed preselected expert formats; output is unweighted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // Canonical format spellings are the fixed public ABI.
pub enum RoutedFormat {
    IQ3_XXS,
    IQ3_S,
    IQ2_S,
    IQ4_NL,
    IQ4_XS,
    Q2_0,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionKind {
    Dense(DenseFormat),
    Routed(RoutedFormat),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionSpec {
    pub kind: ProjectionKind,
    pub rows: usize,
    pub columns: usize,
}

/// One synchronized native Q8_1 activation for fixed routed Gate/Up projections.
/// The original activation stays immutably borrowed until this owner is closed.
/// Callers must scope this owner to one layer/step, never a weight cache.
pub struct RoutedGateUpQ8<'context> {
    pub(super) activation: &'context DeviceBuffer<'context>,
    pub(super) scratch: Option<DeviceBuffer<'context>>,
}

#[derive(Clone, Copy)]
pub(super) struct ProjectionKernels {
    pub(super) module: ffi::ModuleHandle,
    pub(super) dense: Option<ffi::FunctionHandle>,
    pub(super) routed: Option<ffi::FunctionHandle>,
}
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ProjectionShape {
    pub(super) weight_bytes: usize,
    pub(super) activation_bytes: usize,
    pub(super) output_bytes: usize,
    pub(super) scratch_bytes: usize,
    pub(super) temporary_bytes: usize,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) quant_grid: u32,
    pub(super) projection_grid: u32,
}

/// Exact one-column Q5_K matrix geometry: `rows × columns` packed weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q5KProjectionShape {
    pub rows: usize,
    pub columns: usize,
}

/// Exact one-column Q6_K matrix geometry: `rows × columns` packed weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q6KProjectionShape {
    pub rows: usize,
    pub columns: usize,
}
