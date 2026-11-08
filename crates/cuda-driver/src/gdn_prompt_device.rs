//! Literal Original prompt GDN over the physical R/GR arena. No mixed or Block
//! payload roundtrip and no fabricated DeviceBuffer for a carved span.
use super::*;
use crate::original_prefill_arena::OriginalPromptSpan;
use crate::original_prefill_layout::PrefillPhase;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead};
const SCRATCH: usize = 52_428_800;
const HISTORY: usize = 122_880;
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
    failed: bool,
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
}

#[cfg(test)]
#[path = "prefill_stage_gdn_gpu.rs"]
mod stage_gpu_tests;

#[path = "gdn_prompt_device/impl_context.rs"]
mod impl_context;
#[path = "gdn_prompt_device/impl_drop_for_originalgdnpromptdevice.rs"]
mod impl_drop_for_originalgdnpromptdevice;
#[path = "gdn_prompt_device/impl_originalgdnpromptdevice.rs"]
mod impl_originalgdnpromptdevice;
