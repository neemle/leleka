//! Parent module of the prompt device's phases: one child per phase (bring-up, initialize, GR read, inject, PLE,
//! close), each adding methods to OriginalPromptDevice, plus the phase command builders; shares their imports.

use super::{
    A, BufferHandle, C, Context, DeviceBuffer, Error, GR_ENTRIES, GR_PTX, GR_SHA, GrNativeProfile, GrNormRequest,
    KernelModule, LaunchGeometry, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead,
    OriginalDeviceNormedResidual, OriginalDeviceResidual, OriginalPleHistory, OriginalPromptDevice, OriginalPromptRows,
    P, PACK_PTX, PLE_ENTRIES, PLE_PTX, PLE_SHA, PhaseGuards, PleBf16Mode, PleClosedWeights, RESERVE, Result, S,
    ScanExtent, WeightExtent, bytes, combine, encode, fused_scans, kernel, scan_gr, scan_ple,
};

mod gr_read_phases;
mod inject_phases;
mod original_prompt_device_apply_ple;
mod original_prompt_device_bring_up;
mod original_prompt_device_close_modules;
mod original_prompt_device_gr_read_plan;
mod original_prompt_device_initialize_rows;
mod original_prompt_device_inject_gr;
mod original_prompt_device_read_gr;
mod ple_apply_phases;
mod run_phases;
