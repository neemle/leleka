//! Literal Original prompt GDN over the physical R/GR arena. No mixed or Block
//! payload roundtrip and no fabricated DeviceBuffer for a carved span.
use super::{
    Bindings, Context, DeviceBuffer, Error, Functions, GDN_BATCH_EPSILON, GdnBatchStage, GdnNativeFormat,
    GdnPrefillBatch, GdnStream, GdnWidths, Kernel, Result, Role, SLOTS, STATUS_BYTES, combine, decode_statuses, ffi,
    linear, staging,
};
use crate::original_prefill_arena::OriginalPromptSpan;
use crate::original_prefill_layout::PrefillPhase;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead};
const RESERVE: usize = 128 << 20;

pub struct OriginalGdnPromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    profile: crate::GrNativeProfile,
    batch: Option<GdnPrefillBatch<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    history: [Option<DeviceBuffer<'ctx>>; 2],
    /// `prefill_stage.cu`: element-parallel weight dequantization and the kernels with their guards folded in.
    stage: Option<KernelModule>,
    options: GdnPromptOptions,
    /// The EXPERIMENTAL tensor-core scan of the recurrence (`gdn_prefill_tc.cu`): off unless `options` ask, decided
    /// once.
    tensor_core: TensorCoreState,
    failed: bool,
}
/// What the operator chose for the prompt GDN device. Every field is off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnPromptOptions {
    /// `LELEKA_PREFILL_GDN_TC` (EXPERIMENTAL, LOSSY): runs of 128 tokens and more take the chunked tensor-core scan
    /// of the recurrence when the device fits it (sm_120, 48 or more SMs, 97,808 bytes of shared memory a block);
    /// anything else keeps the sequential kernel. Not bitwise equal to it; the lossy gate
    /// decides.
    pub tensor_core_scan: bool,
}
/// Actual complete role owners; source/row/current prior are authenticated by runtime.
pub struct OriginalGdnPromptWeights<'w, 'ctx> {
    pub matrices: [&'w DeviceBuffer<'ctx>; 5], // QKV,Z,Out,Alpha,Beta
    pub formats: [GdnNativeFormat; 3],
    pub aux: [&'w DeviceBuffer<'ctx>; 4],
}
/// The prior state and history of one produced block, and the buffer that receives the next state.
pub struct OriginalGdnPromptState<'a, 'ctx> {
    pub state: &'a DeviceBuffer<'ctx>,
    pub next_state: &'a DeviceBuffer<'ctx>,
    pub history: &'a [f32],
}
enum DeviceCommand {
    Kernel {
        function: ffi::FunctionHandle,
        grid: [u32; 3],
        block: [u32; 3],
        args: ffi::GdnPrefillArguments,
    },
    Gemm {
        bf16: bool,
        x: ffi::BufferHandle,
        w: ffi::BufferHandle,
        y: ffi::BufferHandle,
        n: i32,
        k: i32,
        ldy: i32,
        offset: usize,
        beta: f32,
    },
    /// A `prefill_stage` kernel (1-D grid, 256 threads).
    Stage {
        index: usize,
        grid: u32,
        block: u32,
        args: KernelArguments,
    },
    /// A kernel of the experimental tensor-core scan module (1-D grid, dynamic shared memory).
    TensorCore {
        entry: usize,
        grid: u32,
        block: u32,
        smem: u32,
        args: KernelArguments,
    },
}

impl OriginalGdnPromptDevice<'_> {
    /// The widths of the model this device was created for.
    fn widths(&self) -> GdnWidths {
        GdnWidths::of(self.context.dims())
    }
}

#[cfg(test)]
mod stage_gpu_tests;

mod context;
mod original_gdn_prompt_device;
use original_gdn_prompt_device::TensorCoreState;
mod original_gdn_prompt_device_drop;
