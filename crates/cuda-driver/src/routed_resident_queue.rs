//! Closed routed resident pipeline, using only the original grouped kernels.
//! Completion is a drained real-buffer loan, never a session/row certificate.
use super::{
    Context, DeviceBuffer, Error, FixedOperation, ProjectionKind, ProjectionSpec, Rc, Result, RoutedFormat,
    RoutedGateUpQ8, combine, ffi, projection_shape,
};
#[cfg(test)]
use super::DownColumns;

const TABLE: usize = 512;
const Q8: usize = 46_080;
const STATUS: usize = 20;
const CHARGE: usize = TABLE + Q8 + STATUS;
const RESERVE: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct RoutedResidentWeights<'a, 'buffer> {
    pub gate: &'a DeviceBuffer<'buffer>,
    pub up: &'a DeviceBuffer<'buffer>,
    pub down: &'a DeviceBuffer<'buffer>,
    pub gu_formats: [RoutedFormat; 2],
    pub down_format: RoutedFormat,
}
/// The four real output loans of a resident compose: the gate and up products, the hidden row and the down result.
pub struct RoutedResidentOutputs<'loan, 'buffer> {
    pub gate: &'loan mut DeviceBuffer<'buffer>,
    pub up: &'loan mut DeviceBuffer<'buffer>,
    pub hidden: &'loan mut DeviceBuffer<'buffer>,
    pub down: &'loan mut DeviceBuffer<'buffer>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedResidentRefusal {
    Gate,
    Up,
    Hidden,
    DownQuant,
    Down,
}

pub struct RoutedResidentQueue<'ctx> {
    context: &'ctx Context<'ctx>,
    table: Option<DeviceBuffer<'ctx>>,
    q8: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    finite: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}
/// All four real output loans and all borrowed inputs remain scoped until drain.
/// DownQuant requires the runtime's unchanged ascending-row numerical replay.
pub struct RoutedResidentCompletion<'loan, 'buffer, 'ctx> {
    owner: &'loan mut RoutedResidentQueue<'ctx>,
    hidden: &'loan DeviceBuffer<'buffer>,
    down: &'loan DeviceBuffer<'buffer>,
    flags: [u32; 5],
}
enum Command {
    Finite(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Gu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Swiglu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Down(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "routed_resident_queue_gpu.rs"]
mod gpu;

mod compose_phases;
mod routed_resident_completion;
mod routed_resident_queue_drop;
mod routed_resident_queue_operations;
#[allow(unused_imports)]
use routed_resident_queue_drop::gu_operation;
#[allow(unused_imports)]
use routed_resident_queue_drop::scan;
