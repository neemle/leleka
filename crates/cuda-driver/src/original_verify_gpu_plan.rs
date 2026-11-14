//! The pool's GPU half of a verify-window layer group (expert_source.cpp `expert_pool_dispatch_multi`, plan
//! v0.3 P6, and verify.cpp `Verifier::publish_plan` / `Verifier::fetch_dma`).
//!
//! The pool decides, on THIS layer's routed ids, which distinct experts the GPU computes: the ones resident
//! in the VRAM tier (`OriginalExpertCache` slots) and a PCIe share of the missed ones (staged into the
//! window's `staging` span by DMA on the verifier's copy stream). The plan block it publishes is the literal
//! `GpuPlanSink` layout (`PlanLayout`): `counts = [vram groups, gpu entries, pcie groups, 0]`, `start`,
//! `dst`, `tok`, the u64 `ptr` / `ptr2` arrays and `start2`. Flag A is raised once the block is written (the
//! graph then copies it to the device and runs the VRAM groups while the CPU computes its misses); flag B
//! rises once the PCIe blobs have landed (a host function on the copy stream after the copies, the
//! `cudaLaunchHostFunc` of `fetch_dma`), or at once when nothing is staged.
//!
//! Every pointer comes from an owner, never from the caller: a VRAM group names a cache slot whose fill has
//! completed and whose owner is the routed expert of every entry of the group (checked against the mapped ids
//! the doorbell published), a PCIe group names the three registered bank spans of that same expert.
use super::window_plan::{PlanLayout, staging_blobs_per_group};
use super::{Error, Rc, Result, schedule};
use crate::{MappedExpertBank, OriginalExpertCache, OriginalGpuStream};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};

/// `dma_src[64]` / `pcie_i0[64]`: the most PCIe groups one layer group may stage.
pub const MAX_PCIE_FETCHES: usize = 64;

/// One window group's GPU share: the VRAM groups (a cache slot and the entries `row * k + j` that routed to
/// its expert, ascending) in routing order, then the PCIe groups (staging slot `q` = position) likewise.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OriginalVerifyGpuPlan {
    vram: Vec<(usize, Vec<u16>)>,
    pcie: Vec<Vec<u16>>,
}

/// The registered source of the plan's PCIe groups: `spans[q]` are the gate/up/down spans of PCIe group `q`'s
/// expert. `Some` also routes flag B through the copy stream even when nothing is staged, so the flag only
/// ever rises in copy-stream order once a window stages anything.
pub struct OriginalVerifyPcieSource<'s, 'ctx> {
    pub bank: &'s Rc<MappedExpertBank<'ctx>>,
    pub spans: &'s [[ResidentExpertBankSpan; 3]],
}

// Model-free GPU smoke of the PCIe staging copy: pageable / page-locked / mixed sources, one call per piece and the
// batch call.
#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "original_pcie_copy_gpu_smoke.rs"]
mod pcie_copy_smoke;

#[cfg(test)]
#[path = "original_verify_gpu_plan/tests.rs"]
mod tests;

#[path = "original_verify_gpu_plan/original_verify_gpu_plan_encoding.rs"]
mod original_verify_gpu_plan_encoding;
#[allow(unused_imports)]
use original_verify_gpu_plan_encoding::span_layer;
#[allow(unused_imports)]
pub(crate) use original_verify_gpu_plan_encoding::{PlanEntryShape, encode_plan_block};
#[path = "original_verify_gpu_plan/cpu_sink_publish_gpu_plan.rs"]
mod cpu_sink_publish_gpu_plan;
#[path = "original_verify_gpu_plan/plan_phases.rs"]
mod plan_phases;
#[path = "original_verify_gpu_plan/plan_tier_tally.rs"]
mod plan_tier_tally;
#[allow(unused_imports)]
pub(crate) use cpu_sink_publish_gpu_plan::dma_options;
#[path = "original_verify_gpu_plan/dma_options_for.rs"]
mod dma_options_for;
#[allow(unused_imports)]
use dma_options_for::dma_options_for;
