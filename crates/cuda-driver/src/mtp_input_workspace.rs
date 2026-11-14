//! Closed original MTP input branch. Only admitted stages enter this queue.
//! The runtime retains genuine frame/role/source checks at their original seams.
use super::{
    Admission, Arguments, Context, DeviceBuffer, Error, Operation, Result, admission, combine, ffi, qwen_ffi,
    registered,
};
use crate::{DenseFormat, ProjectionKind, ProjectionSpec, projection_ranges, projection_shape};

const SIZES: [usize; 9] = [10240, 40960, 10240, 10240, 40960, 40960, 40960, 2880, 52];
const TOTAL: usize = 197_492;
const RESERVE: usize = 128 * 1024 * 1024;
const OPERATIONS: [Operation; 3] = [Operation::MtpEmbeddingNorm, Operation::MtpHiddenNorm, Operation::MtpBroadcast];
const STAGES: [&str; 13] = [
    "embedding-norm",
    "embedding-quant",
    "embedding-projection",
    "hidden-norm",
    "hidden-0-quant",
    "hidden-0-projection",
    "hidden-1-quant",
    "hidden-1-projection",
    "hidden-2-quant",
    "hidden-2-projection",
    "hidden-3-quant",
    "hidden-3-projection",
    "broadcast",
];
const QUANT: [usize; 5] = [1, 4, 6, 8, 10];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpInputRefusal {
    NonFinite,
    InvalidQ8Activation,
}

struct Kernels {
    qwen: [ffi::FunctionHandle; 3],
    quant: ffi::FunctionHandle,
    project: ffi::FunctionHandle,
    guard: [ffi::FunctionHandle; 2],
}

/// Nine eagerly charged whole owners; no caller chooses dimensions or ranges.
pub struct MtpInputWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 9],
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    generation: u64,
    failed: bool,
}

/// A fixed ordered prefix; no command is launched by construction or appending.
pub struct MtpInputPrefix<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    weights: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    embedding: Vec<u8>,
    streams: Vec<u8>,
    phase: usize,
    checks: usize,
    refusal: Option<Error>,
}

/// Completed exclusive borrow; no usable stream is returned on numerical refusal.
pub struct MtpInputCompletion<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    _weights: Vec<&'lease DeviceBuffer<'lease>>,
    statuses: [u32; 13],
    refusal: Option<(MtpInputRefusal, &'static str)>,
    values: Box<[f32]>,
    generation: u64,
}
struct Drained<'lease, 'ctx> {
    workspace: &'lease mut MtpInputWorkspace<'ctx>,
    weights: Vec<&'lease DeviceBuffer<'lease>>,
    statuses: [u32; 13],
    refusal: Option<(MtpInputRefusal, &'static str)>,
    deferred: Option<Error>,
    values: Box<[f32]>,
    generation: u64,
}
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Quant(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Common(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "mtp_input_workspace_gpu.rs"]
mod gpu;

#[path = "mtp_input_workspace/mtp_input_completion.rs"]
mod mtp_input_completion;
#[path = "mtp_input_workspace/mtp_input_prefix.rs"]
mod mtp_input_prefix;
#[path = "mtp_input_workspace/mtp_input_workspace_lifecycle.rs"]
mod mtp_input_workspace_lifecycle;
#[allow(unused_imports)]
use mtp_input_workspace_lifecycle::staging;
