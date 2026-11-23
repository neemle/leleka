//! Core handle types of the CUDA driver crate: Driver, Device, Context (budget, poison flag, per-context kernel slots),
//! the fixed-kernel selectors, the projection shape record and the PromptSyncTrace bring-up guard.

use super::{Cell, DeviceBuffer, Rc, RefCell, experimental, ffi, kar_decode_levels, qwen_dispatch};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use super::original_verify;

// The plain error, format and geometry types live in `leleka-cuda-model` (STRA-338 S24); the paths are unchanged.
pub use leleka_cuda_model::{
    Bf16ProjectionShape, DenseFormat, Error, ProjectionKind, ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape,
    Result, RoutedFormat,
};

mod retained;
pub(crate) use retained::Retained;

/// Bring-up: with `LELEKA_BRINGUP_TRACE` and `LELEKA_CUDA_TRACE_SYNC` set (Windows), every kernel launched while a
/// guard is alive is followed by a `cuStreamSynchronize`, so a device fault is named by the launch that caused it (the
/// non-blocking replacement of `CUDA_LAUNCH_BLOCKING`, scoped to the prompt forward because the decode windows would
/// deadlock). Elsewhere the guard does nothing.
pub struct PromptSyncTrace(pub(super) ());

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
    pub(super) retained: Retained,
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
