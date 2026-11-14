//! Opt-in CUDA Driver context and bounded byte buffers, without inference.
//!
//! Enable `cuda-driver` and explicitly call [`Driver::load`] on Linux 64-bit.
//! Resources are confined to their creating thread and borrow their owners.
//! Copies stage owned bytes and synchronize before publishing host output.
//! A failed synchronization poisons the context and intentionally leaks the
//! bounded staging allocation: completion cannot safely be inferred from an
//! error, including a subsequent context-destruction result.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

// Windows: `libc::dlopen` and friends resolve to the shim (Linux keeps the real libc crate).
#[cfg(windows)]
extern crate leleka_libc_shim as libc;
macro_rules! bringup_trace {
    ($($arg:tt)*) => {
        if $crate::bringup_trace_enabled() {
            eprintln!($($arg)*);
        }
    };
}
pub(crate) use bringup_trace;

use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
    rc::Rc,
};

// STRA-338 S24: the pure host-side models live in `leleka-cuda-model`; they keep their paths in this crate.
// Pure halves: command timing (bring-up profiling), host spans, prompt-attention selection and geometry, the
// Original `Prefill::run` schedule, `prefill/moe_mmq.cu` and `core/device.cu` helpers, `native_flash_attn.cu`.
pub(crate) use leleka_cuda_model::bringup_trace_enabled;
pub use leleka_cuda_model::{
    command_profile, device_arena, host_profile, mmq_original_prefill_misc, native_flash_attn,
    original_prefill_schedule, qsa_prompt_attention_select, ring_prefetch, s_gemv_legacy,
};
use leleka_cuda_model::{original_expert_slots, original_mtp_loader, serving_context};

// STRA-338: the plain `pub use` re-exports of the crate root live in `root_exports.rs`.
mod root_exports;
pub use root_exports::*;

// STRA-338: the only reader of the process environment (`env-read` ratchet).
mod settings;

pub mod compute_drain;
mod deferred_status;
mod device_ref;
mod device_slab;
#[allow(unsafe_code)]
mod ffi;
mod gdn_state_finite_guard;
mod gr_read_guard;
mod head_greedy;
mod mmq;
mod mmq_native;
pub mod nvml;
mod original_expert_cache;
#[allow(unsafe_code)]
mod original_gpu_schedule;
mod original_moe_prompt_device;
mod original_prefill_arena;
mod original_prefill_layout;
#[cfg_attr(not(feature = "cuda-driver"), allow(dead_code))]
mod owner_loan;
mod routed_group_workspace;
mod routed_stage_finite_guard;
pub mod vram_ledger;
pub(crate) use mmq::resident::original_group::prefetch_point;
use mmq_native::NativeWeights;
mod moe_group_down_columns;
mod moe_group_projection;
mod mtp_dense_kv;
mod original_mtp_actor;
mod original_mtp_bank;
mod original_mtp_coupled;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_mtp_draft_head;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_mtp_draft_round;
mod original_mtp_draft_vocab;
mod original_mtp_rt;
mod original_session_state;
mod qsa_selected_kv;
mod qwen_dispatch;
#[allow(unsafe_code)]
mod qwen_ffi;

pub mod experimental;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod experimental_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "experimental_gpu_smoke.rs"]
mod experimental_gpu_smoke;
pub mod kar_decode_levels;
// Closed driver programs for native_flash_attn / s_gemv_legacy / device_poison: pins, entry signatures, argument slots
// (pure half).
pub mod closed_kernels;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod closed_kernels_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "closed_kernels_gpu_smoke.rs"]
mod closed_kernels_gpu_smoke;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub mod kar_decode_levels_gpu;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "kar_decode_levels_gpu_smoke.rs"]
mod kar_decode_levels_gpu_smoke;
#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod original_prefill_schedule_crosscheck;
// Model-free stress of DMA out of a read-only file mapping that is page-locked in place, under working-set trimming
// (Windows only).
#[cfg(all(test, windows, feature = "cuda-driver", target_pointer_width = "64"))]
#[path = "mapped_file_dma_stress_gpu.rs"]
mod mapped_file_dma_stress_gpu;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_down_pack_gpu.rs"]
mod moe_down_pack_gpu_tests;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "ple_value_full_gpu.rs"]
mod ple_value_full_gpu_tests;

#[cfg(test)]
mod tests;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod original_mtp_loader_profile_tests;

#[cfg(test)]
#[path = "../tests/projection_family_oracle.rs"]
mod family_expectations;
#[cfg(test)]
mod family_tests;

// Isolated preview only; absent from the serving qualification map.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub mod q6_layer_preview;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "grouped_down_columns_gpu.rs"]
mod grouped_down_columns_gpu;

// Separately selected asynchronous owned-copy adapter; original APIs unchanged.
#[allow(unsafe_code)]
mod api;
mod async_owned_copy;
// The lent-slot refill's batched copies (`LELEKA_REFILL_BATCH`): the call plan (pure) and its issue.
mod refill_batch_copy;
pub use refill_batch_copy::RefillBatchReport;
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "refill_batch_copy_gpu.rs"]
mod refill_batch_copy_gpu;

// Explicit experimental resident pipeline; original entry bodies remain unchanged.
mod routed_resident_queue;

mod mapped_expert_bank;

// Explicit Original prefill transport; no default selection or public raw spans.
#[allow(unsafe_code)]
pub(crate) mod ple_batch_ffi;
mod ple_batch_queue;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gdn_batch_gemm;
mod native_batch_workspace;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_native_batch;

// Literal Original QSA prompt index assets share the admitted native stream.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_index_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_index;

// Genuine page4 INT8 owners and literal Original prompt/decode programs.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod exact_fill;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod kv_stream_gpu;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod moe_prompt_packet_copy;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_native_decode;
mod qsa_native_gate;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_attention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_prompt_attention_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod qsa_prompt_host_ffi;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_kv;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_resolver;

#[allow(unsafe_code)]
mod arch_ptx;
mod gpu_report;
mod original_sampler;
#[allow(unsafe_code)]
mod original_sampler_ffi;
#[allow(unsafe_code)]
mod original_sampler_mapped;
mod original_sampler_params;
mod sealed_ptx;
#[cfg(feature = "sm86")]
mod sm86_table;

mod gdn_prefill_tc;
mod launch_ex;
mod native_prompt_device;
mod prefill_stage;
mod qsa_cluster;
mod qsa_late;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_expert_stager;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod native_parity;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod native_parity_ffi;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod native_head;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_file_expert_source;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) mod original_verify;

// Which compiled assets the Original serve stack needs, and which of them are sealed in this build.
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_serve_assets;
// Session-lineage reads over the verifier QSA journal (see the file header).
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod original_serve_access;

mod bringup_trace_enabled;
#[allow(unused_imports)]
use bringup_trace_enabled::combine;
#[allow(unused_imports)]
use bringup_trace_enabled::valid_size;
mod projection_grids_and_bounds;
#[allow(unused_imports)]
use projection_grids_and_bounds::projection_ranges;
#[allow(unused_imports)]
use projection_grids_and_bounds::projection_shape;
#[allow(unused_imports)]
use projection_grids_and_bounds::q4_k_native_indices_fit;
#[allow(unused_imports)]
use projection_grids_and_bounds::q5_k_shape;
mod q6_k_shape;
#[allow(unused_imports)]
use q6_k_shape::matvec_allocations;
#[allow(unused_imports)]
use q6_k_shape::matvec_shape;
#[allow(unused_imports)]
use q6_k_shape::q6_k_shape;
#[allow(unused_imports)]
use q6_k_shape::vector_shape;
mod context;
mod context_gate_up_projection_admission;
mod context_matvec_k_quant_projections;
mod context_projection_kernel_slots;
mod context_q8_1_and_gate_up_projection;
mod context_unload_close_destroy;
mod device_buffer;

mod prompt_sync_trace_types;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedKernel;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedOperation;
#[allow(unused_imports)]
use prompt_sync_trace_types::FixedPairKernels;
#[allow(unused_imports)]
pub(crate) use prompt_sync_trace_types::PoisonCell;
#[allow(unused_imports)]
use prompt_sync_trace_types::ProjectionKernels;
#[allow(unused_imports)]
use prompt_sync_trace_types::ProjectionShape;
mod q5_kshape_types;
#[allow(unused_imports)]
use q5_kshape_types::CurrentGuard;
#[allow(unused_imports)]
use q5_kshape_types::MatvecShape;
#[allow(unused_imports)]
use q5_kshape_types::Q5KShape;
#[allow(unused_imports)]
use q5_kshape_types::Q6KShape;
