//! The routed-expert pool of the Original verifier window.
//!
//! Per layer group the native verifier hands the pool the group's normed activations and the router's
//! top-10 expert ids and weights (`OriginalVerifyCpuRows`) and expects the unweighted expert outputs back
//! in the mapped destination (`OriginalVerifyCpuSink`, `rows * 10 * 2560` floats, slot `(row, j)` at
//! `(row * 10 + j) * 2560`); the window's combine applies the route weights on the device.
//!
//! `OriginalServePool` is the seam. `CpuExpertPool` is the real owner for the all-CPU tier: every routed
//! expert of the group runs on the native CPU expert kernels over the pinned model's own mapped weights
//! (the exact `PreparedJob`s the CPU-miss tier of the Rust-native decoder uses). With no GPU expert
//! residency this is the literal result of an EMPTY pool plan: the driver publishes the empty plan itself,
//! so no expert is a GPU hit or a PCIe copy and the copy-from-mapped kernel takes every slot from here.
//! A GPU slot cache with a non-empty plan is a different pool implementation behind the same trait
//! (`original_serve_residency::GpuExpertPool`), which hands this pool only the entries it must compute.
use super::original_serve_lookahead::{LayerLayout, RouterLookahead};
use super::{
    contract::{Error, Result},
    cpu_expert_miss::{CpuMissWorkspace, runtime_error, validate_triplet},
    input::binding_error,
};
use crate::model_binding::weight_binding::{
    ModelBinding, MoeExpertWeights, MoeMatrixRole, MoeRoutedSourceScope, RoutedShape,
};
use leleka_cuda_driver::{OriginalGpuStream, OriginalVerifyCpuRows, OriginalVerifyCpuSink};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use leleka_native_cpu_expert::{BorrowedExpert, BorrowedGroup, DirectCpuPool, DownFormat, GateUpFormat};

/// The shape the native CPU expert kernels (`leleka-native-cpu-expert`) and the tables of the direct tier below are
/// compiled for: Flash-Next's hidden width, expert feed-forward width, experts per layer, experts per token and layers.
/// A model of another shape has no CPU expert tier (`native_cpu_shape`).
const HIDDEN: usize = 2560;
const FF: usize = 640;
const TOP_K: usize = 10;
const EXPERTS: i32 = 512;
const LAYERS: usize = 48;
/// Distinct experts prepared, run and scattered per native batch (`MAX_JOBS` is 96; the Original admits
/// at most 16 jobs / 48 MiB of owned bytes per batch, this keeps a margin below that).
const JOBS_PER_BATCH: usize = 12;
const BATCH_ALLOWANCE: usize = 48 << 20;

/// Bring-up timing of the window's host work (`LELEKA_BRINGUP_TRACE` only): per-window sums in ms, printed
/// and reset by the host after each window. Remove together with the other DBG lines.
pub(in crate::qwen_forward) mod window_trace {
    use std::cell::Cell;
    use std::time::Instant;
    pub(in crate::qwen_forward) const NAMES: [&str; 13] = [
        "pool",
        "gpu_split",
        "plan",
        "prepare",
        "start",
        "join",
        "validate",
        "scatter",
        "experts",
        "entries",
        "fetch",
        "pcie_spans",
        "pcie_experts",
    ];
    pub(in crate::qwen_forward) const POOL: usize = 0;
    pub(in crate::qwen_forward) const GPU_SPLIT: usize = 1;
    pub(in crate::qwen_forward) const PLAN: usize = 2;
    pub(in crate::qwen_forward) const PREPARE: usize = 3;
    pub(in crate::qwen_forward) const START: usize = 4;
    pub(in crate::qwen_forward) const JOIN: usize = 5;
    pub(in crate::qwen_forward) const VALIDATE: usize = 6;
    pub(in crate::qwen_forward) const SCATTER: usize = 7;
    pub(in crate::qwen_forward) const EXPERTS: usize = 8;
    pub(in crate::qwen_forward) const ENTRIES: usize = 9;
    pub(in crate::qwen_forward) const FETCH: usize = 10;
    pub(in crate::qwen_forward) const PCIE_SPANS: usize = 11;
    pub(in crate::qwen_forward) const PCIE_EXPERTS: usize = 12;
    thread_local! { static SUMS: Cell<[f64; 13]> = const { Cell::new([0.0; 13]) }; }
    /// A clock only when tracing.
    pub(in crate::qwen_forward) fn now() -> Option<Instant> {
        crate::bringup_trace_enabled().then(Instant::now)
    }
    /// Add the time since `from` to `slot` and restart the clock.
    pub(in crate::qwen_forward) fn lap(slot: usize, from: &mut Option<Instant>) {
        if let Some(at) = from {
            let next = Instant::now();
            add(slot, (next - *at).as_secs_f64() * 1e3);
            *at = next;
        }
    }
    pub(in crate::qwen_forward) fn add(slot: usize, value: f64) {
        if crate::bringup_trace_enabled() {
            SUMS.with(|s| {
                let mut v = s.get();
                v[slot] += value;
                s.set(v);
            });
        }
    }
    pub(in crate::qwen_forward) fn take() -> [f64; 13] {
        SUMS.with(|s| s.replace([0.0; 13]))
    }
}

/// The expert tier of a window group.
pub(in crate::qwen_forward) trait OriginalServePool<'ctx> {
    /// Complete every routed `(row, slot)` of this group into `sink` before returning; an error leaves
    /// the window to be released by the verifier (it never publishes a half-written group).
    fn run_group(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()>;
    /// generate.cpp `apply_pending(false)` at a round start: publish completed adaptive swaps. Nothing to
    /// do without a GPU tier.
    fn apply_pending(&mut self) -> Result<()> {
        Ok(())
    }
    /// generate.cpp `adapt()` beside the commit when `(rounds + 1) % adapt_every == 0`. Nothing to do
    /// without a GPU tier.
    fn begin_adaptation(&mut self, _next_round: u64) -> Result<()> {
        Ok(())
    }
    /// Tier-swap copies are still running on the copy engine (a small host-to-device copy queued now waits for them).
    fn swap_copies_running(&self) -> bool {
        false
    }
}

/// One expert's work in a group: every `(row, slot)` that selected it, rows ascending.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct ExpertJob {
    pub(in crate::qwen_forward) expert: i32,
    pub(in crate::qwen_forward) pairs: Vec<(usize, usize)>,
}

/// How the CPU tier runs a group (`LELEKA_CPU_POOL`, read once when the pool opens).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) enum PoolPath {
    /// Default: every routed expert of the group computed straight from the resident expert bank in one
    /// dispatch over the worker pool, written in place into the mapped destination (no expert copy).
    Direct,
    /// `LELEKA_CPU_POOL=legacy` (A/B arm): owned copies of every expert, batches of 12, re-validation, scatter.
    Legacy,
    /// `LELEKA_CPU_POOL=crosscheck` (diagnostic): the direct path, then the legacy path on the same group,
    /// every computed float compared bit for bit; a difference fails the group.
    Crosscheck,
}

/// The validated spans and formats of one admitted expert.
type OpenedExpert = ([ResidentExpertBankSpan; 3], (GateUpFormat, DownFormat));

/// The direct path's state: the synchronous worker pool, the admitted experts and their bound routes. An
/// expert's three encoded matrices are admitted (every block's FP16 scale finite: the guard
/// `PreparedJob::new` applied to each copy) the first time it is routed to the CPU or PCIe; the admitted
/// spans are retained, so their bank memory stays alive and a later span of the same expert at the same
/// address is the same immutable bytes. The route (a top-10 selecting the expert in slot 0) is immutable
/// bound metadata; every use still checks it against the binding inside a source scope.
struct DirectTier {
    pool: DirectCpuPool,
    held: Vec<Option<[ResidentExpertBankSpan; 3]>>,
    routes: Vec<Option<MoeExpertWeights>>,
    /// One source fence per layer group (default) or one per job (`LELEKA_CPU_POOL_FENCE=job`, A/B arm).
    group_fence: bool,
    /// The router lookahead over a file-mapped source (opt-in: `LELEKA_CPU_POOL_LOOKAHEAD=on`).
    lookahead_enabled: bool,
    lookahead: Option<RouterLookahead>,
    /// Which experts of the next layer the VRAM tier holds (set by the tier before each group).
    next_resident: Vec<bool>,
    /// Admitted experts' validated spans and formats by (layer, expert): the bank spans are immutable, so a group whose
    /// experts are all here skips the per-expert source scope (claude/decode-parity; `LELEKA_OPEN_CACHE=on` enables;
    /// not measured on a device yet).
    opened_cache: Vec<Option<OpenedExpert>>,
    open_cache_on: bool,
    /// Whether a group runs the page-touch pass over its mapped experts (`LELEKA_CPU_PREFETCH=on|off` force it; on
    /// Windows it is
    /// chosen by measurement, see `prefetch_policy`).
    prefetch: super::prefetch_policy::PrefetchPolicy,
}

/// One opened expert of a group: its bank spans, formats and whether it was already admitted.
type Opened = ([ResidentExpertBankSpan; 3], (GateUpFormat, DownFormat), bool);

/// Whether the native CPU expert kernels exist for a model of this shape: they are compiled for Flash-Next's widths
/// only, so a model of any other shape (Qwen4-35B) computes its routed experts on the GPU tiers alone.
pub(in crate::qwen_forward) const fn native_cpu_shape(shape: RoutedShape) -> bool {
    shape.n == HIDDEN
        && shape.ff == FF
        && shape.experts == EXPERTS as usize
        && shape.selected == TOP_K
        && shape.layers == LAYERS
}

/// The all-CPU expert tier over the pinned model's mapped routed weights. For a model without native CPU expert
/// kernels (`native_cpu_shape`) it holds neither tier: it zero-fills the groups the GPU tiers own and refuses a group
/// that needs the CPU with `Error::Unsupported(Stage::MoeExpert)`.
pub(in crate::qwen_forward) struct CpuExpertPool<'a> {
    binding: &'a ModelBinding,
    shape: RoutedShape,
    direct: Option<DirectTier>,
    legacy: Option<CpuMissWorkspace>,
    crosscheck: CrosscheckCounts,
    /// What the last direct group spent in the worker pool (read by the PCIe share controller).
    last_group: ComputeSample,
}
/// The worker pool's wall time in one group and the distinct experts it computed (Strata's `ms_run` / `multi_misses`).
#[derive(Clone, Copy, Default)]
pub(in crate::qwen_forward) struct ComputeSample {
    pub(in crate::qwen_forward) elapsed: std::time::Duration,
    pub(in crate::qwen_forward) experts: usize,
}
#[derive(Default)]
struct CrosscheckCounts {
    groups: u64,
    rows: u64,
}

#[cfg(test)]
mod tests;

mod prefetch_off_file_exists;
use prefetch_off_file_exists::admit_job;
use prefetch_off_file_exists::open_job;
pub(in crate::qwen_forward) use prefetch_off_file_exists::output_offset;
#[cfg(test)]
pub(in crate::qwen_forward) use prefetch_off_file_exists::plan_experts;
pub(in crate::qwen_forward) use prefetch_off_file_exists::plan_experts_where;
use prefetch_off_file_exists::prefetch_off_file_exists;
use prefetch_off_file_exists::same_spans;
pub(in crate::qwen_forward) use prefetch_off_file_exists::scatter;
mod direct_group_steps;
use direct_group_steps::{GroupWork, borrow_experts, compute_into_sink, group_formats};
mod cpu_expert_pool;
mod pool_layer_trace;
use pool_layer_trace::GroupTraceInfo;
mod direct_tier;
mod direct_tier_drop;
use direct_tier_drop::native_cpu_error;
use direct_tier_drop::selection;
use direct_tier_drop::sink_result;
