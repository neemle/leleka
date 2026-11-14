//! Data types of the native head (sampling inputs, payload, dispatch options, kernels, owners, rows, flights,
//! selection) with the size and digest pins of the three sealed PTX assets and the device reserve.

use super::{
    Cell, Command, Context, DeviceBuffer, MappedAllocation, Module, OriginalGpuStream, Rc, RefCell, SamplerParams,
    SamplerPath,
};

// Only integration's pinned compiled Original assets can replace these None values.
pub(super) const NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    7398534,
    [
        129, 163, 153, 12, 20, 62, 69, 29, 172, 121, 72, 98, 207, 115, 63, 95, 65, 33, 245, 42, 160, 112, 80, 197, 110,
        6, 28, 23, 99, 209, 71, 154,
    ],
));
pub(super) const IQ_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    753629,
    [
        102, 211, 230, 34, 238, 79, 184, 182, 113, 146, 138, 115, 218, 231, 3, 133, 228, 65, 93, 180, 122, 213, 52, 45,
        94, 176, 210, 80, 123, 234, 181, 228,
    ],
));
pub(super) const SAMPLER_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    497892,
    [
        134, 61, 177, 61, 198, 80, 35, 32, 110, 177, 164, 95, 41, 212, 185, 144, 166, 89, 87, 186, 21, 215, 131, 194,
        50, 155, 189, 136, 236, 97, 51, 63,
    ],
));
pub(super) const RESERVE: usize = 128 * 1024 * 1024;
/// Actual sampling inputs, not a row, graph, or accepted-prefix certificate.
#[derive(Clone, Copy)]
pub struct NativeHeadSampling<'a, 'ctx> {
    pub position: u64,
    pub params: SamplerParams,
    pub history: Option<&'a DeviceBuffer<'ctx>>,
    pub history_len: usize,
    pub path: SamplerPath,
    pub enabled: bool,
}
/// The bytes of a native output head as the model file stores them: its quantisation kind, the column count, the
/// vocabulary rows and the raw row payload.
#[derive(Clone, Copy)]
pub struct NativeHeadPayload<'a> {
    pub kind: u32,
    pub columns: usize,
    pub vocabulary: usize,
    pub bytes: &'a [u8],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeHeadDispatch {
    pub multi_exact: bool,
    pub old_iq: bool,
}
pub(super) struct Kernels {
    pub(super) native: Option<Module>,
    pub(super) iq: Option<Module>,
    pub(super) sampler: Option<Module>,
    /// `chain_window.ptx` (claude/chain-kernels), loaded only when a chain group that launches from the head module set
    /// is on.
    pub(super) chain: Option<Module>,
}
pub(super) struct SamplingScratch<'ctx> {
    pub(super) stream: usize,
    pub(super) buffer: Option<DeviceBuffer<'ctx>>,
    pub(super) entries: usize,
    pub(super) failed: usize,
    pub(super) retired: Vec<DeviceBuffer<'ctx>>,
}
// C++ MtpDrafter borrows NativeHead::weights() from the model-owned head.  The
// direct Rust port keeps that exact allocation, but represents the model-owner
// lifetime with Rc so a retained MTP graph cannot outlive the allocation during
// teardown.  This is an ownership translation only: it never copies or
// repacks the vocabulary matrix.
pub(super) struct HeadOwned<'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) weights: Option<Rc<DeviceBuffer<'ctx>>>,
    pub(super) scalar_q8: Option<DeviceBuffer<'ctx>>,
    pub(super) kernels: Option<Kernels>,
    pub(super) kind: u32,
    pub(super) n: usize,
    pub(super) vocab: usize,
    pub(super) dispatch: NativeHeadDispatch,
    pub(super) failed: Cell<bool>,
    pub(super) sampling: RefCell<Vec<SamplingScratch<'ctx>>>,
}
pub struct OriginalNativeHead<'ctx> {
    pub(super) inner: Rc<HeadOwned<'ctx>>,
}
/// Real fixed-T mixed, quantized activation, logits and mapped sampler output.
/// All graph-referenced owners stay in the closed graph resource itself.
pub struct OriginalNativeHeadRows<'ctx> {
    pub(super) head: Rc<HeadOwned<'ctx>>,
    pub(super) mixed: Option<DeviceBuffer<'ctx>>,
    pub(super) q8: Option<DeviceBuffer<'ctx>>,
    pub(super) logits: Option<DeviceBuffer<'ctx>>,
    /// `t` sampled ids, then one word: the finite verdict of the logits when the graph carries it.
    pub(super) mapped: Option<MappedAllocation>,
    pub(super) commands: RefCell<Vec<Command>>,
    pub(super) t: usize,
    pub(super) failed: Cell<bool>,
    /// `LELEKA_SM120_ACCEPT_ON_DEVICE`: the verify graph of these rows ends with the finite scan (set before capture).
    pub(super) verdict_in_graph: Cell<bool>,
}
pub struct NativeHeadFlight<'a, 'ctx> {
    pub(super) rows: &'a mut OriginalNativeHeadRows<'ctx>,
    pub(super) stream: &'a mut OriginalGpuStream<'ctx>,
    pub(super) active: bool,
}
pub struct NativeHeadSelection {
    pub(super) ids: Box<[i32]>,
    pub(super) position: u64,
    pub(super) vocabulary: usize,
}
pub(super) struct EmbedOwned<'ctx> {
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) mapped: Option<MappedAllocation>,
    pub(super) device: Option<DeviceBuffer<'ctx>>,
    pub(super) kernels: Option<Module>,
    pub(super) kind: u32,
    pub(super) n: usize,
    pub(super) vocab: usize,
    pub(super) row: usize,
    pub(super) failed: Cell<bool>,
}
pub struct OriginalNativeEmbed<'ctx> {
    pub(super) inner: Rc<EmbedOwned<'ctx>>,
}
pub struct NativeEmbedFlight<'a, 'ctx> {
    pub(super) embed: &'a OriginalNativeEmbed<'ctx>,
    pub(super) stream: &'a mut OriginalGpuStream<'ctx>,
    pub(super) _output: &'a mut DeviceBuffer<'ctx>,
    pub(super) commands: Option<Command>,
    pub(super) active: bool,
}
pub struct OriginalNativeEmbedRows<'ctx> {
    pub(super) embed: Rc<EmbedOwned<'ctx>>,
    pub(super) tokens: Option<DeviceBuffer<'ctx>>,
    pub(super) output: Option<DeviceBuffer<'ctx>>,
    pub(super) commands: RefCell<Vec<Command>>,
    pub(super) t: usize,
}
