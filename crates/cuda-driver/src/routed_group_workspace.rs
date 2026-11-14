//! Exclusive fixed grouped-native transport storage; no numerical certificate.
use super::{
    Context, DeviceBuffer, Error, FixedKernel, FixedOperation, NativeWeights, ProjectionKind, ProjectionShape,
    ProjectionSpec, Result, RoutedFormat, RoutedGateUpQ8, combine, ffi, projection_ranges, projection_shape,
};
#[cfg(test)]
use super::{DownColumns, Driver, MmqFormat, MmqWeights, RoutedFiniteStage, RoutedStageFiniteGuard};

const TABLE_BYTES: usize = 64 * 8;
const Q8_BYTES: usize = 64 * 720;
const ALLOCATED_BYTES: usize = TABLE_BYTES + Q8_BYTES + 4;

/// The column count and weight format of one grouped routed down projection.
#[derive(Clone, Copy)]
pub struct RoutedDownShape {
    pub columns: usize,
    pub format: RoutedFormat,
}
pub struct RoutedGroupWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    table: Option<DeviceBuffer<'ctx>>,
    q8: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    failed: bool,
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "routed_group_workspace_gpu.rs"]
mod gpu;

// Additive closed column loan: all preceding workspace methods are byte-exact.
/// Borrowed transport initialization, not a stage finite or row certificate.
/// Exact prepared owners and the exclusive workspace stay borrowed throughout.
pub struct RoutedColumnsLoan<'ws, 'cols, 'activation, 'ctx> {
    workspace: &'ws mut RoutedGroupWorkspace<'ctx>,
    columns: &'cols [&'cols RoutedGateUpQ8<'activation>],
    table_uploaded: bool,
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "routed_columns_loan_gpu.rs"]
mod loan_gpu;

mod context;
mod routed_group_down_projection;
