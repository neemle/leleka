//! Literal Original selected INT8 v2 MMA/exp2 prompt attention, admitted T1..8192.
//! Completion attests real full scans and a drained actual stream, not row provenance.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, LaunchGeometry, Module};
use crate::qsa_prompt_attention_select::{
    DeviceCaps, PoolPresence, PromptAttnKernel, SelectSwitches, SelectionArrays, Shapes, VARIANT_ENTRIES, select,
};
use crate::qsa_prompt_kv::{QsaKvSnapshot, QsaPromptKv, QsaPromptStage, checked};
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
/// The selection arrays of the INT8 prompt path: stride 2051, ids and steps present.
const QWEN_SELECTION: SelectionArrays = SelectionArrays { cap: 2051, has_ids_and_steps: true };
/// Actual whole borrowed producer buffers; never a selection/finite certificate.
pub struct QsaAttentionInputs<'loan, 'buffers> {
    pub(crate) q: &'loan DeviceBuffer<'buffers>,
    pub(crate) ids: &'loan DeviceBuffer<'buffers>,
    pub(crate) steps: &'loan DeviceBuffer<'buffers>,
    pub(crate) t: usize,
}
/// The prompt KV one attention pass reads: the stage owning the current pools, the KV, and the snapshot fixing its
/// extent. They travel together because the attention addresses the pools through all three.
pub struct QsaAttendedKv<'loan, 'kv, 'ctx> {
    pub stage: &'loan QsaPromptStage<'ctx>,
    pub kv: &'kv QsaPromptKv<'ctx>,
    pub snapshot: &'loan QsaKvSnapshot,
}
pub const QSA_PROMPT_ATTENTION_BYTES: usize = 1_572_868; //64*6144 F32 +4B status
pub struct QsaPromptAttention<'ctx> {
    capacity: usize,
    context: &'ctx Context<'ctx>,
    output: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    /// `qsa_prompt_attention_variants.ptx` (v1 / FP16 / K8V4 kernels), loaded on first use only; the default v2
    /// path never touches it and stays byte-for-byte what it was.
    variants: Option<Module>,
    switches: SelectSwitches,
    /// Floats of one query/output row of the kernel set the module was loaded for (`query_row_words`).
    row_words: usize,
    failed: bool,
}
pub struct QsaPromptAttentionCompletion<'loan, 'ctx> {
    owner: &'loan mut QsaPromptAttention<'ctx>,
    _stage: &'loan QsaPromptStage<'ctx>,
    _snapshot: &'loan QsaKvSnapshot,
    t: usize,
}

mod device_attention;

mod resident_attention;

pub(crate) use resident_attention::OriginalQsaAttendedKv;
pub use resident_attention::OriginalQsaResidentAttention;

mod attention_launch_plan;
mod qsa_attention_inputs;
mod qsa_prompt_attention_drop;
pub(crate) use qsa_prompt_attention_drop::guard_grid;
