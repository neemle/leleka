//! Literal Original prompt Product grouping. Affine layer -> staged group ->
//! finite Down owner; no external ready bit or borrowed fabricated weight view.
use super::{
    Context, DeviceBuffer, Error, Layout, MmqFormat, MmqWorkspace, QueuedCommand, Result, STATUS, bytes, combine,
    commands, ffi,
};
#[cfg(test)]
use super::Driver;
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
const FORMATS: [MmqFormat; 7] = [
    MmqFormat::Iq3XxsGateUp,
    MmqFormat::Iq2SGateUp,
    MmqFormat::Iq3SGateUp,
    MmqFormat::Iq4XsGateUp,
    MmqFormat::Iq4NlGateUp,
    MmqFormat::Iq4NlDown,
    MmqFormat::Q2Down,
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
    buffers: [Option<DeviceBuffer<'ctx>>; 12],
    modules: [Option<ffi::ModuleHandle>; 3],
    swiglu: Option<ffi::FunctionHandle>,
    gather: Option<ffi::FunctionHandle>,
    gu_finite: Option<ffi::FunctionHandle>,
    functions: [[Option<ffi::FunctionHandle>; 11]; 7],
    fixups: [[Option<ffi::FunctionHandle>; 11]; 7],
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
#[path = "mmq_original_ring.rs"]
mod copy_ring;
use copy_ring::GatherDest;
pub(crate) use copy_ring::prefetch_point;
pub use copy_ring::{OriginalMmqCopySchedule, PrefetchSource, PrefetchTarget, RingExperts};

// Closed global issuer consumer. Old per-layer/synchronous producers unchanged.
#[path = "mmq_original_stream_all.rs"]
mod stream_all_mmq;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[path = "mmq_original_group_stress_gpu.rs"]
mod stress_gpu;

#[path = "mmq_original_group/asset.rs"]
mod asset;
#[allow(unused_imports)]
pub(crate) use asset::asset;
#[allow(unused_imports)]
pub use asset::original_mmq_group_bank_bytes;
#[allow(unused_imports)]
use asset::sizes;
#[path = "mmq_original_group/kind.rs"]
mod kind;
#[allow(unused_imports)]
use kind::format_index;
#[allow(unused_imports)]
use kind::kind;
#[allow(unused_imports)]
use kind::layout;
#[allow(unused_imports)]
use kind::shared;
#[path = "mmq_original_group/copy_ring_layer.rs"]
mod copy_ring_layer;
#[path = "mmq_original_group/mmq_workspace.rs"]
mod mmq_workspace;
#[path = "mmq_original_group/original_mmq_layer.rs"]
mod original_mmq_layer;
#[path = "mmq_original_group/original_mmq_output.rs"]
mod original_mmq_output;
