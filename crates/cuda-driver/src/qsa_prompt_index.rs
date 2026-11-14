//! Closed literal Original prompt RMS/RoPE, three-launch index append and TC/radix selection.
//! Output buffers are genuine exact-T owners, not fabricated active-prefix DeviceBuffers.
use super::{
    Context, CurrentGuard, DeviceBuffer, DeviceRef, Error, OriginalQsaMappedAppend, OriginalQsaMappedJournal, Result,
    combine, ffi,
};
use crate::{
    NativeBatchWorkspace,
    qsa_index_ffi::{Arg as A, Arguments, Launch, Module},
};
const INDEX: &[u8] = include_bytes!("qsa_prompt_indexer.ptx");
const SELECT: &[u8] = include_bytes!("qsa_prompt_select.ptx");
const POSTOPS: &[u8] = include_bytes!("qsa_prompt_postops.ptx");
const DECODE_POSTOPS: &[u8] = include_bytes!("qsa_decode_postops.ptx");
const CAP: usize = 2051;
const RESERVE: usize = 128 * 1024 * 1024;
/// Frozen trained-context (262144 cells) value; internal sizing uses `sizes()` of the serving context.
pub const QSA_PROMPT_INDEX_BYTES: usize =
    65537 * 128 * 4 + 384 * 4 + 128 * 4 + 4 + 64 * (128 + 12288 + 512 + 65538) * 4 + 64 + 8;
pub struct QsaPromptIndexWorkspace<'ctx> {
    capacity: usize,
    sizes: [usize; 11],
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    module: Option<Module>,
    late: Option<crate::ple_batch_ffi::KernelModule>,
    failed: bool,
}
pub struct QsaPromptIndexState {
    end: u32,
    p0: u32,
    t: u32,
    initial_tail: [f32; 384],
    rounded: Box<[f32]>,
    pooled: Box<[f32]>,
    tail: Box<[f32]>,
    dead: Box<[f32]>,
}
pub struct QsaPromptIndexPrefix<'state> {
    state: &'state QsaPromptIndexState,
    end: u32,
    tail: [f32; 384],
}
pub struct QsaPromptSelection<'lease, 'ctx> {
    owner: &'lease mut QsaPromptIndexWorkspace<'ctx>,
    outputs: [Option<DeviceBuffer<'ctx>>; 5],
    t: u32,
    p0: u32,
    state: QsaPromptIndexState,
}

mod index_rows;
#[allow(unused_imports)]
use index_rows::SelectRequest;
pub(crate) use index_rows::{ArenaRows, IndexProgramSpans};
pub use index_rows::{QsaChunkRows, QsaIndexPrior};

#[path = "qsa_prompt_device_index.rs"]
mod device_index;

#[path = "qsa_prompt_device.rs"]
mod prompt_device;
pub(crate) use prompt_device::kv_stage_spans_of;
pub use prompt_device::{
    OriginalQsaDeviceSelection, OriginalQsaPromptDevice, OriginalQsaPromptWeights, QsaChunkPrior, QsaKvAppendTarget,
};

#[path = "qsa_resident_index.rs"]
mod resident_index;
pub use resident_index::{
    OriginalQsaIndexBatch, OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, ResidentContinuation,
};
#[path = "qsa_resident_index_program.rs"]
mod resident_program;

#[path = "qsa_resident_transfer.rs"]
#[allow(unsafe_code)]
pub(crate) mod resident_transfer;

pub use prompt_device::{
    OriginalQsaResidentAppendTarget, OriginalQsaResidentPromptDevice, OriginalQsaResidentSelection,
};
#[path = "qsa_resident_scalar_index.rs"]
mod resident_scalar_index;
pub use resident_scalar_index::{OriginalQsaResidentScalarIndex, OriginalQsaResidentScalarSelection, ScalarStepRows};

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub use resident_index::verification_commit::{OriginalQsaOwners, OriginalVerifyQsaJournal, OriginalVerifyRope};

mod max_blocks;
#[allow(unused_imports)]
use max_blocks::encode;
#[allow(unused_imports)]
use max_blocks::max_blocks;
#[allow(unused_imports)]
use max_blocks::sizes;
mod append_select;
mod index_run;
mod qsa_prompt_index_read_and_close;
mod qsa_prompt_index_workspace;
mod run_launches;
mod run_phases;
