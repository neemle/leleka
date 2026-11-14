//! The original GDN prompt device: a device-resident program of the GDN layer over a prompt block, split into
//! construction, close, buffer binding, command-list building, tensor-core scan, drain and the produce entry point.

use super::{
    A, Bindings, C, Context, DeviceBuffer, DeviceCommand, Error, Functions, GDN_BATCH_EPSILON, GdnBatchStage,
    GdnNativeFormat, GdnPrefillBatch, GdnPromptOptions, GdnStream, HISTORY, HISTORY_WORDS, HV, Kernel, KernelArguments,
    KernelModule, N, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead, OriginalGdnPromptDevice,
    OriginalGdnPromptState, OriginalGdnPromptWeights, OriginalPromptSpan, PrefillPhase, RESERVE, Result, Role, S,
    SCRATCH, SLOTS, STATE_WORDS, STATUS_BYTES, ZV, combine, decode_statuses, ffi, linear, staging,
};

mod gdn_prompt_run_buffer_binder;
mod original_gdn_prompt_device_admit_open;
mod original_gdn_prompt_device_close;
mod original_gdn_prompt_device_drain;
mod prompt_block_produce;
mod prompt_command_list;
mod prompt_tensor_core_scan;
use gdn_prompt_run_buffer_binder::{Binder, Carve, Carved, Handles, Phase};
pub(super) use prompt_tensor_core_scan::TensorCoreState;
