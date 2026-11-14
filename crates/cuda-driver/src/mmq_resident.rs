//! Exclusive resident transport. Every proof owns its actual workspace lease.
use super::{
    Context, DeviceBuffer, Error, FixedOperation, Layout, MmqExperiment, MmqFormat, MmqProfile, MmqWeights,
    NativeWeights, ProjectionKind, ProjectionSpec, Result, RoutedFormat, bytes, combine, ffi, original_formats_asset,
    projection_shape,
};
#[cfg(test)]
use super::{Device, DownColumns, Driver, MmqRequest, finite_f32, qwen_ffi};
#[path = "mmq_native_activation.rs"]
pub(crate) mod native_activation;
#[path = "mmq_native_down.rs"]
mod native_down;
#[path = "iq3_native_integer_mma.rs"]
pub(crate) mod native_integer;
#[path = "mmq_original_group.rs"]
pub(crate) mod original_group;
const INPUT: usize = 0;
const CHUNK: usize = 1;
const GROUP: usize = 2;
const GATE: usize = 3;
const UP: usize = 4;
const HIDDEN: usize = 5;
const DOWN_Q8: usize = 6;
const DOWN: usize = 7;
const SCRATCH: usize = 8;
const IDS: usize = 9;
const STATUS: usize = 10;
// Each command owns its fixed ABI Box. Moving the vector never moves the
// pointees; all owners remain live until the final synchronize and context pop.
type DownCopyHandles = (ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle);
enum QueuedCommand {
    Helper(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    OriginalSwiglu(ffi::FunctionHandle, u32, ffi::MmqOriginalSwigluArguments),
    OriginalHelper(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    OriginalGather(ffi::FunctionHandle, u32, ffi::MmqOriginalGatherArguments),
    Quantize(ffi::FunctionHandle, Layout, ffi::MmqQuantArguments),
    NativeQuantize(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Project(ffi::FunctionHandle, Layout, u32, ffi::MmqArguments),
    Fixup(ffi::FunctionHandle, u32, ffi::MmqFixupArguments),
    Swiglu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    NativeDown(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    NativeIntegerDot(ffi::FunctionHandle, u32, ffi::Iq3NativeIntegerArguments),
    NativeIntegerReduce(ffi::FunctionHandle, u32, ffi::Iq3NativeIntegerArguments),
}
/// Explicit experimental workspace, precharged before lazy expert cache growth.
pub struct MmqWorkspace<'ctx> {
    experiment: Option<MmqExperiment<'ctx>>,
    context: &'ctx Context<'ctx>,
    helper: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 3]>,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    failed: bool,
    native_activation: Option<native_activation::NativeActivation<'ctx>>,
    native_integer: Option<native_integer::NativeInteger<'ctx>>,
    original_group: Option<original_group::OriginalGroupBank<'ctx>>,
}
pub struct MmqChunkActivation<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
pub struct MmqGroupActivation<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
pub struct MmqHidden<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
/// Immutable actual finite Down output. No public mutable device view.
pub struct FiniteMmqOutput<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_resident_gpu.rs"]
mod mmq_resident_gpu_tests;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_native_resident_gpu.rs"]
mod mmq_native_resident_gpu_tests;

#[path = "mmq_resident/asset.rs"]
mod asset;
#[allow(unused_imports)]
pub(crate) use asset::asset;
#[allow(unused_imports)]
use asset::commands;
#[path = "mmq_resident/mmq_workspace_drop.rs"]
mod mmq_workspace_drop;
/// The workspace slots of one projection: the packed activation and the output.
#[derive(Clone, Copy)]
struct ProjectionSlots {
    packed: usize,
    out: usize,
}
#[path = "mmq_resident/mmq_workspace.rs"]
mod mmq_workspace;
