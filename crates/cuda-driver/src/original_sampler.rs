//! Original sampler host dispatch and model-owned resources. This producer samples
//! actual logits; it does not mint model/session/accepted-prefix authority.
use crate::original_sampler_ffi::{Arg, Command, KernelModule, SamplerLaunchShape};
use crate::original_sampler_mapped::MappedAllocation;
use crate::{Context, DeviceBuffer, Error, Result, combine};
use std::ffi::CStr;
const HIST: usize = 4096;
const DRAFTS: usize = 8;
const RESERVE: usize = 128 * 1024 * 1024;
const ENTRIES: &[&CStr] = &[
    c"sampler_greedy_kernel",
    c"sampler_kernel",
    c"sampler_one_block_kernel",
    c"sampler_split_part_kernel",
    c"sampler_split_merge_kernel",
    c"coupled_stage_kernel",
    c"coupled_penalize_kernel",
    c"coupled_merge_kernel",
];
// Root supplies only a pinned NUL-terminated compiled Original asset after integration.
// No executable placeholder and no environment substitution.
const ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    475756,
    [
        89, 26, 163, 221, 165, 47, 65, 240, 209, 149, 65, 108, 240, 147, 150, 37, 104, 210, 248, 61, 111, 118, 42, 150,
        120, 190, 97, 148, 108, 236, 183, 91,
    ],
));
pub use crate::original_sampler_params::SamplerParams;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerPath {
    Split,
    OneBlock,
    Old,
}
struct Launch {
    entry: usize,
    grid: [u32; 2],
    block: u32,
    shared: u32,
    args: Command,
}
/// One verify window to sample: the logits of all its rows, the row count and the per-row token histories.
#[derive(Clone, Copy)]
pub struct SampleWindow<'a, 'ctx> {
    pub logits: &'a DeviceBuffer<'ctx>,
    pub rows: usize,
    pub histories: &'a [i32],
}

/// How the window is sampled: the sampler parameters, the kernel path and whether the launch is graph-captured.
#[derive(Clone, Copy)]
pub struct SampleRequest {
    pub params: SamplerParams,
    pub path: SamplerPath,
    pub is_captured: bool,
}

pub struct OriginalSampler<'ctx> {
    context: &'ctx Context<'ctx>,
    module: Option<KernelModule>,
    mapped: Option<MappedAllocation>,
    // scratch/history/output/params/ring/prob/cell/sub_to_id/id_to_sub
    buffers: [Option<DeviceBuffer<'ctx>>; 9],
    rows: usize,
    vocab: usize,
    history: usize,
    subset: Option<usize>,
    next_draft: Option<usize>,
    failed: bool,
    scratch_entries: usize,
    scratch_failed: usize,
    retired: Vec<DeviceBuffer<'ctx>>,
}

mod asset_fn;
#[allow(unused_imports)]
use asset_fn::asset;
mod impl_drop_for_originalsampler;
mod impl_originalsampler;
#[allow(unused_imports)]
pub(crate) use impl_drop_for_originalsampler::sampler_asset_sealed;
