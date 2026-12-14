//! Literal Original prompt Product grouping. Affine layer -> staged group ->
//! finite Down owner; no external ready bit or borrowed fabricated weight view.
#[cfg(test)]
use super::Driver;
use super::{
    Context, DeviceBuffer, Error, Layout, MmqFormat, MmqWorkspace, QueuedCommand, Result, STATUS, bytes, combine,
    commands, ffi,
};
use leleka_model_format::qwen4exp::ServedExpertForm;
const X: usize = 0;
const ROW_IDS: usize = 1;
const IDENTITY: usize = 2;
const BOUNDS: usize = 3;
const WG: usize = 4;
const WD: usize = 5;
const GU: usize = 6;
const H: usize = 7;
const HQ: usize = 8;
const XQ: usize = 9;
const D: usize = 10;
const TMP: usize = 11;
const WIDTHS: [u32; 11] = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128];
/// Every format of the grouped path; those of `MmqFormat::qwen4_only` are served by the Qwen4-35B kernel set alone.
const FORMATS: [MmqFormat; 16] = [
    MmqFormat::Iq3XxsGateUp,
    MmqFormat::Iq2SGateUp,
    MmqFormat::Iq3SGateUp,
    MmqFormat::Iq4XsGateUp,
    MmqFormat::Iq4NlGateUp,
    MmqFormat::Iq4NlDown,
    MmqFormat::Q2Down,
    MmqFormat::Iq2XxsGateUp,
    MmqFormat::Iq2XsGateUp,
    MmqFormat::Iq3XxsDown,
    MmqFormat::Iq3SDown,
    MmqFormat::Iq2SDown,
    MmqFormat::Q8GateUp,
    MmqFormat::Q8Down,
    MmqFormat::TrellisGateUp,
    MmqFormat::TrellisDown,
];
// ROOT seals actual compiled bytes; None is an intentional fail-closed source donor.
const SEALED: [Option<(usize, [u8; 32])>; 3] = [
    Some((
        6091,
        [
            169, 19, 153, 54, 0, 135, 140, 237, 209, 40, 190, 224, 247, 118, 137, 81, 25, 229, 86, 227, 63, 42, 215,
            13, 173, 240, 142, 158, 26, 126, 185, 189,
        ],
    )),
    Some((
        13083404,
        [
            234, 13, 183, 133, 5, 40, 158, 142, 116, 58, 85, 46, 242, 61, 237, 152, 214, 104, 164, 137, 198, 121, 160,
            228, 72, 147, 176, 0, 68, 91, 72, 199,
        ],
    )),
    Some((
        1455509,
        [
            168, 199, 81, 145, 186, 142, 247, 164, 87, 32, 130, 72, 80, 214, 76, 244, 67, 69, 155, 48, 188, 83, 121,
            171, 128, 126, 184, 62, 38, 20, 136, 63,
        ],
    )),
];
pub(crate) struct OriginalGroupBank<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: u32,
    arena_only: bool,
    /// The form of weight-file experts whose formats are among those this bank loads and sizes for.
    weight_files: Option<ServedExpertForm>,
    buffers: [Option<DeviceBuffer<'ctx>>; 12],
    modules: [Option<ffi::ModuleHandle>; 8],
    swiglu: Option<ffi::FunctionHandle>,
    /// The IQ1_M Gate/Up dot kernel, loaded only for the Qwen4-35B kernel set.
    iq1m_gate_up: Option<ffi::FunctionHandle>,
    gather: Option<ffi::FunctionHandle>,
    /// The gather of trellis experts, loaded only for a bank that serves them.
    trellis_gather: Option<ffi::FunctionHandle>,
    gu_finite: Option<ffi::FunctionHandle>,
    functions: [[Option<ffi::FunctionHandle>; 11]; FORMATS.len()],
    fixups: [[Option<ffi::FunctionHandle>; 11]; FORMATS.len()],
    failed: bool,
}
/// A closed borrow of the genuine affine GR product keeps all arena spans
/// alive until the last group drain. No public raw address can implement it.
trait GroupArena {
    fn span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)>;
}
/// Owns the genuine sorted repeated source row IDs and all expert bounds.
/// Every group must stage all actual whole G/U/D owners before numerical use.
pub struct OriginalMmqLayer<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    arena: Option<&'lease dyn GroupArena>,
    counts: Vec<u32>,
    bounds: Vec<u32>,
    total: u32,
    next: usize,
    staged: usize,
    formats: Option<[MmqFormat; 3]>,
    completed: bool,
}
/// Which projection to run: the format, whether it is the Down projection, and the tile width.
#[derive(Clone, Copy)]
struct ProjectSpec {
    format: MmqFormat,
    down: bool,
    width: u32,
}
/// The workspace slots one projection reads and writes: the weights, the packed activation and the output.
#[derive(Clone, Copy)]
struct ProjectSlots {
    weights: usize,
    packed: usize,
    out: usize,
}
/// One finite scan: the scanned buffer, its element count, whether it is a Q8 image, and the refusal label.
#[derive(Clone, Copy)]
struct FiniteScan {
    source: ffi::BufferHandle,
    amount: usize,
    q8: bool,
    label: &'static str,
}
/// The workspace slots of one quantization: the input, the packed output and the optional row ids.
#[derive(Clone, Copy)]
struct QuantizeSlots {
    input: usize,
    packed: usize,
    ids: Option<usize>,
}
/// The layer of one stream-all run: its id, the ascending expert ids and the three formats.
#[derive(Clone, Copy)]
pub struct OriginalStreamAllLayer<'a> {
    pub layer: u8,
    pub experts: &'a [u32],
    pub formats: [MmqFormat; 3],
}
pub struct OriginalMmqOutput<'lease, 'layer, 'ctx> {
    layer: &'lease mut OriginalMmqLayer<'layer, 'ctx>,
}

// Additive literal Original stream/event adapter. Old synchronous APIs above
// remain whole-byte unchanged, including their original default finite errors.
mod copy_ring;
use copy_ring::GatherDest;
pub(crate) use copy_ring::prefetch_point;
pub use copy_ring::{OriginalMmqCopySchedule, PrefetchSource, PrefetchTarget, RingExperts};

// Closed global issuer consumer. Old per-layer/synchronous producers unchanged.
mod stream_all_mmq;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod stress_gpu;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod weight_file_reference_gpu;

mod asset;
pub(crate) use asset::asset;
pub use asset::original_mmq_group_bank_bytes;
mod iq1m_gate_up;
mod q8_module;
mod trellis_module;
mod widths;
pub(crate) use widths::GroupWidths;
mod kind;
use kind::format_index;
use kind::kind;
use kind::layout;
use kind::served;
use kind::shared;
mod copy_ring_layer;
mod copy_ring_projection;
mod mmq_workspace;
mod original_mmq_layer;
mod original_mmq_output;
