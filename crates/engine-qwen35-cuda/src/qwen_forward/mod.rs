//! Physical Qwen stage registry. Declaring a stage does not implement it.
//! The shared contract and explicit incomplete shells arrive in phase B.

mod bound_expert;
pub(crate) mod contract;
pub(crate) mod dense_weight_cache;
pub(crate) mod executor;
pub(crate) mod gdn;
pub(crate) mod gr;
pub(crate) mod input;
pub(crate) mod kar_ple_cache;
pub(crate) mod moe_expert;
pub(crate) mod moe_route;
// Original Strata prefill MoE router + shared expert over a whole micro-window of genuine FFN reads.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod loaded_target_owners;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod moe_prefill_batch;
pub(crate) mod moe_weight_cache;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod oracle_capture;
pub(crate) mod output;
pub(crate) mod qsa_attention;
pub(crate) mod qsa_index;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prefill_batch;
mod router_scratch;
pub(crate) mod session;
pub(crate) mod step_sampler;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(dead_code)]
pub(crate) mod cpu_expert_miss;

pub(crate) mod mtp;
pub(crate) mod mtp_attention;
pub(crate) mod mtp_decode;
pub(crate) mod mtp_experts;
pub(crate) mod mtp_gr;

pub(crate) mod q6_attention_columns;

mod chunk_module_owners;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod layer0_mmq_observation;

mod shared_expert_workspace;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod owner_wall_profile;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_prompt_index;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_decode_attention;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_decode_index;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod qsa_native_resources;

pub(crate) mod original_sampler;
// Sampled mode-17 serve glue: called by the serve port once it implements run_window.
#[allow(dead_code)]
pub(crate) mod original_sampled_serve;

pub(crate) mod prompt_device_rows;
// LELEKA_BRINGUP_TRACE-gated per-stage timing of the batched Original prefill.
pub(crate) mod prefill_profile;

// Literal Original serve draft/verification scheduling; actual device adapters own execution.
pub(crate) use leleka_engine_core::spec::adaptive as original_spec_adaptive;
pub(crate) mod original_serve_engine;
pub(crate) mod original_spec_adaptive_env;
pub(crate) mod original_spec_controller;
pub(crate) mod original_spec_draft;
pub(crate) use leleka_engine_core::spec::policy as original_spec_policy;
pub(crate) mod original_spec_suffix;
// Per-round checks over the whole token history, proportional to what was appended since the last round.
pub(crate) mod token_memo;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_cache_startup;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_file_cache_source;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) mod output_native;

// The selected Original MTP owner joins the exact native output, retained
// weights and one shared scalar/full/ring layout.  Execution still enters only
// through the verified-session adapter, never through host-made row metadata.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_mtp_full_owner;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_mtp_verified_adapter;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_serve_native;
// Teacher forcing for the quality gate: nothing installs a sequence outside the smoke.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod quality_force;

// The routed-expert tier of the Original verifier window (all-CPU pool over the pinned mapped weights).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_lookahead;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_pool;
mod prefetch_policy;
// The VRAM expert tier of that window (R4 residency, PCIe share, adaptive swaps, prompt-path slot loan).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_config;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_host;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_ledger;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_serve_qwen4_plan_tests;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_request;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_residency;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod original_serve_residency_gpu;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_seed;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_stack;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod original_serve_verifier;
// Operator profile of the serve path's host phases (LELEKA_SERVE_PROFILE).
pub(crate) mod original_serve_profile;
