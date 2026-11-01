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
use super::{
    contract::{Error, Result},
    cpu_expert_miss::{runtime_error, validate_triplet, CpuMissWorkspace},
    input::binding_error,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeExpertWeights, MoeMatrixRole, MoeRoutedSourceScope};
use leleka_cuda_driver::{OriginalGpuStream, OriginalVerifyCpuRows, OriginalVerifyCpuSink};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use super::original_serve_lookahead::{LayerLayout, RouterLookahead};
use leleka_native_cpu_expert::{BorrowedExpert, BorrowedGroup, DirectCpuPool, DownFormat, GateUpFormat};

const HIDDEN: usize = 2560;
const TOP_K: usize = 10;
const EXPERTS: i32 = 512;
/// Distinct experts prepared, run and scattered per native batch (`MAX_JOBS` is 96; the Original admits
/// at most 16 jobs / 48 MiB of owned bytes per batch, this keeps a margin below that).
const JOBS_PER_BATCH: usize = 12;
const BATCH_ALLOWANCE: usize = 48 << 20;

/// Bring-up timing of the window's host work (`LELEKA_BRINGUP_TRACE` only): per-window sums in ms, printed
/// and reset by the host after each window. Remove together with the other DBG lines.
pub(in crate::qwen_forward) mod window_trace {
    use std::cell::Cell;
    use std::time::Instant;
    pub(in crate::qwen_forward) const NAMES: [&str; 13] =
        ["pool", "gpu_split", "plan", "prepare", "start", "join", "validate", "scatter", "experts", "entries", "fetch", "pcie_spans", "pcie_experts"];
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

/// A bring-up file (`LELEKA_CPU_PREFETCH_OFF_FILE`, A/B inside one engine): while it exists the page-touch pass is skipped, whatever the policy says.
fn prefetch_off_file_exists() -> bool {
    static FILE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    FILE.get_or_init(|| std::env::var_os("LELEKA_CPU_PREFETCH_OFF_FILE").map(std::path::PathBuf::from)).as_ref().is_some_and(|f| f.exists())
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
}

/// One expert's work in a group: every `(row, slot)` that selected it, rows ascending.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::qwen_forward) struct ExpertJob {
    pub(in crate::qwen_forward) expert: i32,
    pub(in crate::qwen_forward) pairs: Vec<(usize, usize)>,
}

/// Group the router's ids by expert. Experts are visited in first-use order (row-major), pairs keep
/// ascending `(row, slot)`; a pair is never listed twice and every pair is listed once.
#[cfg(test)]
pub(in crate::qwen_forward) fn plan_experts(ids: &[i32], rows: usize) -> Result<Vec<ExpertJob>> {
    plan_experts_where(ids, rows, None)
}

/// `plan_experts` over the entries `include[row * 10 + slot]` selects (all when `None`); every id is still
/// validated. The GPU tier's entries are left out: the CPU only writes their rows as zeros.
pub(in crate::qwen_forward) fn plan_experts_where(ids: &[i32], rows: usize, include: Option<&[bool]>) -> Result<Vec<ExpertJob>> {
    if rows == 0 || rows > 8 || ids.len() != rows * TOP_K || include.is_some_and(|m| m.len() != ids.len()) {
        return Err(Error::InvalidDimension);
    }
    let mut jobs: Vec<ExpertJob> = Vec::new();
    jobs.try_reserve_exact(ids.len()).map_err(|_| Error::InputAllocation)?;
    let mut index = [usize::MAX; EXPERTS as usize];
    for row in 0..rows {
        let mut seen = [false; EXPERTS as usize];
        for slot in 0..TOP_K {
            let expert = ids[row * TOP_K + slot];
            if !(0..EXPERTS).contains(&expert) {
                return Err(Error::InvalidExpert);
            }
            // top-k ids of one row are distinct; a repeat is a corrupt plan, never silently merged
            if std::mem::replace(&mut seen[expert as usize], true) {
                return Err(Error::InvalidExpert);
            }
            if include.is_some_and(|m| !m[row * TOP_K + slot]) {
                continue;
            }
            let at = &mut index[expert as usize];
            if *at == usize::MAX {
                *at = jobs.len();
                jobs.push(ExpertJob { expert, pairs: Vec::new() });
            }
            jobs[*at].pairs.push((row, slot));
        }
    }
    Ok(jobs)
}

/// Offset of slot `(row, slot)` in the group's output, in floats.
pub(in crate::qwen_forward) const fn output_offset(row: usize, slot: usize) -> usize {
    (row * TOP_K + slot) * HIDDEN
}

/// Scatter one expert's output rows (one per pair, pair order) into the group output.
pub(in crate::qwen_forward) fn scatter(out: &mut [f32], job: &ExpertJob, values: &[f32]) -> Result<()> {
    if values.len() != job.pairs.len() * HIDDEN {
        return Err(Error::InvalidDimension);
    }
    for (i, &(row, slot)) in job.pairs.iter().enumerate() {
        let at = output_offset(row, slot);
        out.get_mut(at..at + HIDDEN)
            .ok_or(Error::InvalidDimension)?
            .copy_from_slice(&values[i * HIDDEN..(i + 1) * HIDDEN]);
    }
    Ok(())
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
impl PoolPath {
    pub(in crate::qwen_forward) fn from_env() -> Self {
        match std::env::var("LELEKA_CPU_POOL").as_deref() {
            Ok("legacy") => Self::Legacy,
            Ok("crosscheck") => Self::Crosscheck,
            _ => Self::Direct,
        }
    }
}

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
    /// experts are all here skips the per-expert source scope (claude/decode-parity; `LELEKA_OPEN_CACHE=on` enables; not measured on a device yet).
    opened_cache: Vec<Option<([ResidentExpertBankSpan; 3], (GateUpFormat, DownFormat))>>,
    open_cache_on: bool,
    /// Whether a group runs the page-touch pass over its mapped experts (`LELEKA_CPU_PREFETCH=on|off` force it; on Windows it is
    /// chosen by measurement, see `prefetch_policy`).
    prefetch: super::prefetch_policy::PrefetchPolicy,
}

/// One opened expert of a group: its bank spans, formats and whether it was already admitted.
type Opened = ([ResidentExpertBankSpan; 3], (GateUpFormat, DownFormat), bool);

/// The per-job checks inside a scope whose members are this job's route: binding, the actual gate/up/down
/// descriptors of exactly this layer and expert, their formats and the bank spans; `held` says whether the
/// same spans were admitted before.
fn open_job(
    source: &mut MoeRoutedSourceScope<'_, '_>,
    binding: &ModelBinding,
    layer: u32,
    expert: u32,
    held: &Option<[ResidentExpertBankSpan; 3]>,
) -> Result<Opened> {
    source.validate_binding(binding).map_err(binding_error)?;
    let keys = [
        source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ];
    if keys.iter().any(|k| k.layer != layer || k.expert != Some(expert)) {
        return Err(Error::IdentityMismatch);
    }
    let format = validate_triplet(keys).map_err(runtime_error)?;
    let spans = [
        source.bank_span(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.bank_span(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.bank_span(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ];
    let ready = held.as_ref().is_some_and(|h| same_spans(h, &spans));
    Ok((spans, format, ready))
}

/// First use (or a different span): admit every row of the job's actual matrices and retain them.
fn admit_job(
    source: &mut MoeRoutedSourceScope<'_, '_>,
    held: &mut Option<[ResidentExpertBankSpan; 3]>,
    spans: &[ResidentExpertBankSpan; 3],
) -> Result<()> {
    *held = None;
    let checked = [
        source.mapped_span(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.mapped_span(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.mapped_span(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ];
    if !same_spans(&checked, spans) {
        return Err(Error::IdentityMismatch);
    }
    *held = Some(checked);
    Ok(())
}

fn same_spans(a: &[ResidentExpertBankSpan; 3], b: &[ResidentExpertBankSpan; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.bytes().as_ptr() == y.bytes().as_ptr() && x.bytes().len() == y.bytes().len())
}

impl DirectTier {
    /// Admit every routed expert of every layer now (stack open), through the same `open_group` admission the decode runs at an
    /// expert's first CPU or PCIe use (source scope, descriptor checks, the full FP16-scale scan of `mapped_span`): the checks are
    /// unchanged, they only stop costing the decode its first use of each expert (~50 us each on the 5090 host, 1.3 ms per round
    /// in the first request of a fresh process). Returns how many were admitted. `LELEKA_CPU_ADMIT_EAGER=off`: first use, as before.
    fn admit_all(&mut self, binding: &ModelBinding) -> Result<usize> {
        let all: Vec<u32> = (0..EXPERTS as u32).collect();
        let mut admitted = 0usize;
        for layer in 0..48u32 {
            for chunk in all.chunks(64) {
                admitted += self.open_group(binding, layer, chunk, |_, _| Ok(()))?.iter().filter(|(_, _, ready)| !*ready).count();
            }
        }
        Ok(admitted)
    }

    fn start_lookahead(&mut self, binding: &ModelBinding) -> Result<RouterLookahead> {
        let mut routers: Vec<Box<[u16]>> = Vec::new();
        let mut layouts: Vec<LayerLayout> = Vec::new();
        for layer in 0..48u32 {
            let weights = binding.moe_route_weights(layer).map_err(binding_error)?;
            let block = binding.moe_route_matrix_block(&weights, 0, EXPERTS as usize).map_err(binding_error)?;
            routers.push(block.bytes().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect());
            let at = Self::index(layer, 0)?;
            if self.routes[at].is_none() {
                let selected = std::array::from_fn(|i| i as u32);
                self.routes[at] = Some(binding.moe_expert_weights(layer, selected).map_err(binding_error)?);
            }
            let members = [(self.routes[at].as_ref().ok_or(Error::IdentityMismatch)?, 0)];
            let layout = binding.with_moe_routed_source(&members, binding_error, |source| {
                let spans = [
                    source.bank_span(0, MoeMatrixRole::Gate).map_err(binding_error),
                    source.bank_span(0, MoeMatrixRole::Up).map_err(binding_error),
                    source.bank_span(0, MoeMatrixRole::Down).map_err(binding_error),
                ];
                let finish = source.finish().map_err(binding_error);
                let mut layout: LayerLayout = [(0, 0); 3];
                for (slot, span) in layout.iter_mut().zip(spans) {
                    let span = span?;
                    *slot = ((span.bytes().as_ptr() as usize).wrapping_sub(span.offset()), span.bytes().len());
                }
                finish.map(|()| layout)
            })?;
            layouts.push(layout);
        }
        RouterLookahead::start(routers, layouts).ok_or(Error::InputAllocation)
    }

    fn index(layer: u32, expert: u32) -> Result<usize> {
        if layer >= 48 || expert >= EXPERTS as u32 {
            return Err(Error::InvalidExpert);
        }
        Ok(layer as usize * EXPERTS as usize + expert as usize)
    }

    /// Open every expert of one layer group (under one source fence, or one per job), let `between`
    /// see the opened spans (the mapped source's prefetch), then admit the first-use experts. The
    /// result keeps the order of `experts`.
    fn open_group(
        &mut self,
        binding: &ModelBinding,
        layer: u32,
        experts: &[u32],
        between: impl FnOnce(&mut DirectCpuPool, &[Opened]) -> Result<()>,
    ) -> Result<Vec<Opened>> {
        if self.open_cache_on && !experts.is_empty() {
            let mut all = true;
            for &expert in experts {
                all &= self.opened_cache[Self::index(layer, expert)?].is_some();
            }
            if all {
                let mut opened: Vec<Opened> = Vec::new();
                opened.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
                for &expert in experts {
                    let (spans, format) = self.opened_cache[Self::index(layer, expert)?].as_ref().ok_or(Error::IdentityMismatch)?;
                    opened.push((spans.clone(), *format, true));
                }
                between(&mut self.pool, &opened)?;
                return Ok(opened);
            }
        }
        for &expert in experts {
            let at = Self::index(layer, expert)?;
            if self.routes[at].is_none() {
                // A route that selects `expert` in slot 0 (cache_original_prompt.rs `original_expert_spans`).
                let selected = std::array::from_fn(|i| (expert + i as u32) % EXPERTS as u32);
                self.routes[at] = Some(binding.moe_expert_weights(layer, selected).map_err(binding_error)?);
            }
        }
        let DirectTier { pool, held, routes, group_fence, .. } = self;
        let mut members: Vec<[(&MoeExpertWeights, usize); 1]> = Vec::new();
        members.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        for &expert in experts {
            members.push([(routes[Self::index(layer, expert)?].as_ref().ok_or(Error::IdentityMismatch)?, 0)]);
        }
        let mut opened: Vec<Opened> = Vec::new();
        opened.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        if members.is_empty() {
            return Ok(opened);
        }
        if *group_fence {
            binding.with_moe_routed_group_source(&members, binding_error, |source| {
                for (i, &expert) in experts.iter().enumerate() {
                    if i > 0 {
                        source.retarget(&members[i][..]).map_err(binding_error)?;
                    }
                    opened.push(open_job(source, binding, layer, expert, &held[Self::index(layer, expert)?])?);
                }
                between(pool, &opened)?;
                for (i, &expert) in experts.iter().enumerate() {
                    if !opened[i].2 {
                        let _admit = super::original_serve_profile::span("cpu.admit");
                        source.retarget(&members[i][..]).map_err(binding_error)?;
                        admit_job(source, &mut held[Self::index(layer, expert)?], &opened[i].0)?;
                    }
                }
                source.finish().map_err(binding_error)
            })?;
        } else {
            for (i, &expert) in experts.iter().enumerate() {
                let at = Self::index(layer, expert)?;
                let job = binding.with_moe_routed_source(&members[i], binding_error, |source| {
                    let job = open_job(source, binding, layer, expert, &held[at]);
                    let finish = source.finish().map_err(binding_error);
                    job.and_then(|job| finish.map(|()| job))
                })?;
                opened.push(job);
            }
            between(pool, &opened)?;
            for (i, &expert) in experts.iter().enumerate() {
                if !opened[i].2 {
                    let _admit = super::original_serve_profile::span("cpu.admit");
                    let at = Self::index(layer, expert)?;
                    binding.with_moe_routed_source(&members[i], binding_error, |source| {
                        let admitted = admit_job(source, &mut held[at], &opened[i].0);
                        let finish = source.finish().map_err(binding_error);
                        admitted.and_then(|()| finish)
                    })?;
                }
            }
        }
        if self.open_cache_on {
            for (i, &expert) in experts.iter().enumerate() {
                let at = Self::index(layer, expert)?;
                // admitted now (first use) or before: both leave `held` equal to the opened spans
                if self.held[at].as_ref().is_some_and(|h| same_spans(h, &opened[i].0)) && self.opened_cache[at].is_none() {
                    self.opened_cache[at] = Some((opened[i].0.clone(), opened[i].1));
                }
            }
        }
        Ok(opened)
    }
}

/// The all-CPU expert tier over the pinned model's mapped routed weights.
pub(in crate::qwen_forward) struct CpuExpertPool<'a> {
    binding: &'a ModelBinding,
    direct: Option<DirectTier>,
    legacy: Option<CpuMissWorkspace>,
    crosscheck: CrosscheckCounts,
}
#[derive(Default)]
struct CrosscheckCounts {
    groups: u64,
    rows: u64,
}
impl<'a> CpuExpertPool<'a> {
    pub(in crate::qwen_forward) fn new(binding: &'a ModelBinding, workers: i32) -> Result<Self> {
        Self::with_path(binding, workers, PoolPath::from_env())
    }
    pub(in crate::qwen_forward) fn with_path(binding: &'a ModelBinding, workers: i32, path: PoolPath) -> Result<Self> {
        if binding.expert_count() != EXPERTS as u32 || binding.expert_used_count() != TOP_K as u32 {
            return Err(Error::IdentityMismatch);
        }
        let direct = match path {
            PoolPath::Legacy => None,
            PoolPath::Direct | PoolPath::Crosscheck => {
                let pool = DirectCpuPool::new(workers).map_err(|e| runtime_error(native_cpu_error(e)))?;
                let table = 48 * EXPERTS as usize;
                let mut held = Vec::new();
                held.try_reserve_exact(table).map_err(|_| Error::InputAllocation)?;
                held.resize_with(table, || None);
                let mut routes = Vec::new();
                routes.try_reserve_exact(table).map_err(|_| Error::InputAllocation)?;
                routes.resize_with(table, || None);
                let group_fence = std::env::var("LELEKA_CPU_POOL_FENCE").as_deref() != Ok("job");
                if !group_fence {
                    eprintln!("leleka-serve cpu expert pool: one source fence per job (LELEKA_CPU_POOL_FENCE=job)");
                }
                // Opt-in, like the Original's: on the 8-core laptop with a warm page cache it measured no gain, and
                // its router GEMVs (~0.7 ms per layer) compete with the workers for the cores.
                let lookahead_enabled = std::env::var("LELEKA_CPU_POOL_LOOKAHEAD").as_deref() == Ok("on");
                let mut opened_cache = Vec::new();
                opened_cache.try_reserve_exact(table).map_err(|_| Error::InputAllocation)?;
                opened_cache.resize_with(table, || None);
                let open_cache_on = std::env::var("LELEKA_OPEN_CACHE").as_deref() == Ok("on");
                let mut tier = DirectTier { pool, held, routes, group_fence, lookahead_enabled, lookahead: None, next_resident: vec![false; EXPERTS as usize], opened_cache, open_cache_on,
                    prefetch: super::prefetch_policy::PrefetchPolicy::new(super::prefetch_policy::Mode::from_value(std::env::var("LELEKA_CPU_PREFETCH").ok().as_deref(), cfg!(windows))) };
                if admit_eager() {
                    let started = std::time::Instant::now();
                    let n = tier.admit_all(binding)?;
                    eprintln!("leleka-serve cpu expert pool: {n} routed experts admitted at open in {:.2} s (LELEKA_CPU_ADMIT_EAGER=off admits at first use)", started.elapsed().as_secs_f64());
                }
                Some(tier)
            }
        };
        let legacy = match path {
            PoolPath::Direct => None,
            PoolPath::Legacy | PoolPath::Crosscheck => Some(CpuMissWorkspace::new(binding, workers).map_err(runtime_error)?),
        };
        if path != PoolPath::Direct {
            eprintln!("leleka-serve cpu expert pool: {path:?} path (LELEKA_CPU_POOL)");
        }
        Ok(Self { binding, direct, legacy, crosscheck: CrosscheckCounts::default() })
    }
}
impl<'ctx> OriginalServePool<'ctx> for CpuExpertPool<'_> {
    fn run_group(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        _copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        self.run_entries(rows, sink, None)
    }
}
impl CpuExpertPool<'_> {
    /// Compute the entries `include` selects (all when `None`) and write the group's output: every computed
    /// `(row, slot)` gets its expert's row, every other one zeros (the GPU tier owns it; expert_source.cpp
    /// memsets the reused pinned row rather than skipping it).
    pub(in crate::qwen_forward) fn run_entries(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, '_>,
        include: Option<&[bool]>,
    ) -> Result<()> {
        let count = rows.ids.len() / TOP_K;
        if rows.layer >= 48
            || rows.activation.len() != count * HIDDEN
            || rows.ids.len() != count * TOP_K
            || rows.route_weights.len() != count * TOP_K
        {
            return Err(Error::InvalidDimension);
        }
        let mut clock = window_trace::now();
        let plan_span = super::original_serve_profile::span("cpu.plan");
        let plan = plan_experts_where(rows.ids, count, include)?;
        drop(plan_span);
        window_trace::lap(window_trace::PLAN, &mut clock);
        window_trace::add(window_trace::EXPERTS, plan.len() as f64);
        window_trace::add(window_trace::ENTRIES, plan.iter().map(|j| j.pairs.len()).sum::<usize>() as f64);
        if self.direct.is_some() {
            self.run_direct(&rows, sink, include, &plan, &mut clock)?;
            if self.legacy.is_some() {
                let results = self.legacy_results(&rows, &plan, &mut clock)?;
                return self.compare(sink, &plan, &results);
            }
            return Ok(());
        }
        let results = self.legacy_results(&rows, &plan, &mut clock)?;
        let mut failure = None;
        let written = sink.with_output(|out| {
            if out.len() != count * TOP_K * HIDDEN {
                failure = Some(Error::InvalidDimension);
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
            if let Some(mask) = include {
                for (entry, _) in mask.iter().enumerate().filter(|(_, computed)| !**computed) {
                    out[entry * HIDDEN..(entry + 1) * HIDDEN].fill(0.0);
                }
            }
            for (job_index, values) in &results {
                if let Err(error) = scatter(out, &plan[*job_index], values) {
                    failure = Some(error);
                    return Err(leleka_cuda_driver::Error::InvalidQwenShape);
                }
            }
            Ok(())
        });
        window_trace::lap(window_trace::SCATTER, &mut clock);
        sink_result(written, failure)
    }

    /// The direct path: per expert one source scope (`admitted_expert`), then the whole group in one
    /// synchronous dispatch writing every computed row in place.
    fn run_direct(
        &mut self,
        rows: &OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, '_>,
        include: Option<&[bool]>,
        plan: &[ExpertJob],
        clock: &mut Option<std::time::Instant>,
    ) -> Result<()> {
        let binding = self.binding;
        let layer = rows.layer as u32;
        let count = rows.ids.len() / TOP_K;
        let tier = self.direct.as_mut().ok_or(Error::IdentityMismatch)?;
        if let Some(lookahead) = &tier.lookahead {
            let resident = &tier.next_resident;
            lookahead.submit(rows.layer, rows.activation, |e| resident[e]);
        }
        tier.next_resident.fill(false);
        let mut ids: Vec<u32> = Vec::new();
        ids.try_reserve_exact(plan.len()).map_err(|_| Error::InputAllocation)?;
        for job in plan {
            ids.push(u32::try_from(job.expert).map_err(|_| Error::InvalidExpert)?);
        }
        let mut fetch_ms = 0.0f64;
        let group_started = std::time::Instant::now();
        let use_pass = tier.prefetch.decide(prefetch_off_file_exists());
        let mut any_mapped = false;
        let open_span = super::original_serve_profile::span("cpu.open");
        let opened = tier.open_group(binding, layer, &ids, |pool, opened| {
            let mapped = opened.iter().any(|(spans, _, _)| spans.iter().any(ResidentExpertBankSpan::file_mapped));
            let Some(&(_, (gu, down), _)) = opened.first() else { return Ok(()) };
            any_mapped |= mapped;
            if mapped && use_pass {
                // The file-mapped source (the Original's --mmap-experts): every page of the group's experts is
                // advised and faulted in on all workers at once, before the admission scans and the compute.
                let started = window_trace::now();
                let mut refs: Vec<BorrowedExpert<'_>> = Vec::new();
                refs.try_reserve_exact(opened.len()).map_err(|_| Error::InputAllocation)?;
                for (spans, _, _) in opened {
                    refs.push(BorrowedExpert { gate: spans[0].bytes(), up: spans[1].bytes(), down: spans[2].bytes(), pairs: &[] });
                }
                for chunk in refs.chunks(leleka_native_cpu_expert::MAX_JOBS) {
                    pool.prefetch(gu, down, chunk).map_err(|e| runtime_error(native_cpu_error(e)))?;
                }
                fetch_ms = started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        })?;
        drop(open_span);
        if tier.lookahead_enabled && tier.lookahead.is_none() && opened.iter().any(|(s, _, _)| s.iter().any(ResidentExpertBankSpan::file_mapped)) {
            // Once: the routers' BF16 host copies and the bank layout of every layer, then the thread.
            tier.lookahead_enabled = false;
            match tier.start_lookahead(binding) {
                Ok(lookahead) => {
                    eprintln!("leleka-serve cpu expert pool: router lookahead on (mapped experts, LELEKA_CPU_POOL_LOOKAHEAD=on)");
                    tier.lookahead = Some(lookahead);
                }
                Err(e) => eprintln!("leleka-serve cpu expert pool: WARNING: router lookahead not started ({e:?})"),
            }
        }
        let mut formats = None;
        for (_, format, _) in &opened {
            if *formats.get_or_insert(*format) != *format {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut experts: Vec<BorrowedExpert<'_>> = Vec::new();
        experts.try_reserve_exact(plan.len()).map_err(|_| Error::InputAllocation)?;
        for (job, (spans, _, _)) in plan.iter().zip(&opened) {
            experts.push(BorrowedExpert { gate: spans[0].bytes(), up: spans[1].bytes(), down: spans[2].bytes(), pairs: &job.pairs });
        }
        window_trace::lap(window_trace::PREPARE, clock);
        window_trace::add(window_trace::PREPARE, -fetch_ms);
        window_trace::add(window_trace::FETCH, fetch_ms);
        let mut failure = None;
        let sink_span = super::original_serve_profile::span("cpu.sink");
        let written = sink.with_output(|out| {
            if out.len() != count * TOP_K * HIDDEN {
                failure = Some(Error::InvalidDimension);
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
            let zero_span = super::original_serve_profile::span("cpu.zero");
            if let Some(mask) = include {
                for (entry, _) in mask.iter().enumerate().filter(|(_, computed)| !**computed) {
                    out[entry * HIDDEN..(entry + 1) * HIDDEN].fill(0.0);
                }
            }
            drop(zero_span);
            let _compute_span = super::original_serve_profile::span("cpu.compute");
            if let Some((gu, down)) = formats {
                // At most 80 distinct experts per group, so one dispatch (MAX_JOBS is 96).
                for chunk in experts.chunks(leleka_native_cpu_expert::MAX_JOBS) {
                    let group = BorrowedGroup { tokens: rows.activation, experts: chunk, stride: TOP_K };
                    if let Err(e) = tier.pool.compute_group(gu, down, &group, out) {
                        failure = Some(runtime_error(native_cpu_error(e)));
                        return Err(leleka_cuda_driver::Error::InvalidQwenShape);
                    }
                }
            }
            Ok(())
        });
        window_trace::lap(window_trace::JOIN, clock);
        drop(sink_span);
        if let Some(stages) = tier.pool.take_timing() {
            for (name, ms) in leleka_native_cpu_expert::POOL_TIMING_NAMES.iter().copied().zip(stages) {
                super::original_serve_profile::add(name, ms);
            }
        }
        if any_mapped && failure.is_none() && !plan.is_empty() {
            tier.prefetch.record(use_pass, group_started.elapsed().as_secs_f64() * 1e3 / plan.len() as f64);
            if let Some(line) = tier.prefetch.status_line() {
                eprintln!("{line}");
            }
        }
        sink_result(written, failure)
    }

    /// The VRAM tier tells the router lookahead which experts of `layer` it holds (before each group).
    pub(in crate::qwen_forward) fn set_next_resident(&mut self, resident: impl Fn(usize) -> bool) {
        if let Some(tier) = self.direct.as_mut().filter(|t| t.lookahead.is_some()) {
            for (e, slot) in tier.next_resident.iter_mut().enumerate() {
                *slot = resident(e);
            }
        }
    }
    pub(in crate::qwen_forward) fn lookahead_running(&self) -> bool {
        self.direct.as_ref().is_some_and(|t| t.lookahead.is_some())
    }

    /// The PCIe tier's (or an adaptive swap's) source spans of `experts` of `layer`, through the same
    /// per-job validation and one-time row admission as the CPU's own experts, under one source fence;
    /// `None` on the legacy path (the caller keeps its per-expert full scan).
    pub(in crate::qwen_forward) fn admitted_spans(&mut self, layer: u32, experts: &[u32]) -> Option<Result<Vec<[ResidentExpertBankSpan; 3]>>> {
        let binding = self.binding;
        let tier = self.direct.as_mut()?;
        Some(tier.open_group(binding, layer, experts, |_, _| Ok(())).map(|opened| opened.into_iter().map(|(spans, _, _)| spans).collect()))
    }

    /// The legacy path's results: owned copies, batches of `JOBS_PER_BATCH` joined in turn, every result
    /// re-validated against a re-opened source. `(plan index, rows)` for the caller to scatter.
    fn legacy_results(
        &mut self,
        rows: &OriginalVerifyCpuRows<'_>,
        plan: &[ExpertJob],
        clock: &mut Option<std::time::Instant>,
    ) -> Result<Vec<(usize, Box<[f32]>)>> {
        let binding = self.binding;
        let layer = rows.layer as u32;
        let cpu = self.legacy.as_mut().ok_or(Error::IdentityMismatch)?;
        // Every batch is prepared, run and joined before the next; results are held until the whole
        // group is complete so the mapped destination is written in one bounded pass.
        let mut results: Vec<(usize, Box<[f32]>)> = Vec::new();
        results.try_reserve_exact(plan.len()).map_err(|_| Error::InputAllocation)?;
        for (batch_index, batch) in plan.chunks(JOBS_PER_BATCH).enumerate() {
            let mut jobs = Vec::new();
            jobs.try_reserve_exact(batch.len()).map_err(|_| Error::InputAllocation)?;
            for job in batch {
                let (first_row, first_slot) = job.pairs[0];
                let selected = selection(rows.ids, first_row)?;
                let weights = binding.moe_expert_weights(layer, selected).map_err(binding_error)?;
                let members = [(&weights, first_slot)];
                let mut inputs: Vec<&[f32]> = Vec::new();
                inputs.try_reserve_exact(job.pairs.len()).map_err(|_| Error::InputAllocation)?;
                for &(row, _) in &job.pairs {
                    inputs.push(&rows.activation[row * HIDDEN..(row + 1) * HIDDEN]);
                }
                let prepared = binding.with_moe_routed_source(&members, binding_error, |source| {
                    let prepared = cpu.prepare_scoped(binding, source, 0, &inputs).map_err(runtime_error)?;
                    source.finish().map_err(binding_error)?;
                    Ok(prepared)
                })?;
                jobs.push(prepared);
            }
            window_trace::lap(window_trace::PREPARE, clock);
            let pending = cpu.start(jobs, BATCH_ALLOWANCE).map_err(runtime_error)?;
            window_trace::lap(window_trace::START, clock);
            let completed = pending.join().map_err(runtime_error)?;
            window_trace::lap(window_trace::JOIN, clock);
            if completed.len() != batch.len() {
                return Err(Error::IdentityMismatch);
            }
            for (k, (done, job)) in completed.into_iter().zip(batch).enumerate() {
                // Re-open the source and require the finished rows to belong to exactly this expert's
                // gate/up/down descriptors before they may reach the window.
                let (first_row, first_slot) = job.pairs[0];
                let weights = binding.moe_expert_weights(layer, selection(rows.ids, first_row)?).map_err(binding_error)?;
                let members = [(&weights, first_slot)];
                binding.with_moe_routed_source(&members, binding_error, |source| {
                    let keys = [
                        source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
                        source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
                        source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
                    ];
                    if !done.matches(binding, &keys) || done.values().len() != job.pairs.len() * HIDDEN {
                        return Err(Error::IdentityMismatch);
                    }
                    source.finish().map_err(binding_error)?;
                    Ok(())
                })?;
                results.push((batch_index * JOBS_PER_BATCH + k, done.into_values()));
            }
            window_trace::lap(window_trace::VALIDATE, clock);
        }
        Ok(results)
    }

    /// Crosscheck: the direct rows already in the destination against the legacy rows, bit for bit.
    fn compare(&mut self, sink: &mut OriginalVerifyCpuSink<'_, '_>, plan: &[ExpertJob], results: &[(usize, Box<[f32]>)]) -> Result<()> {
        let mut differing = 0usize;
        let mut compared = 0usize;
        let mut failure = None;
        let read = sink.with_output(|out| {
            for (job_index, values) in results {
                let job = &plan[*job_index];
                if values.len() != job.pairs.len() * HIDDEN {
                    failure = Some(Error::InvalidDimension);
                    return Err(leleka_cuda_driver::Error::InvalidQwenShape);
                }
                for (i, &(row, slot)) in job.pairs.iter().enumerate() {
                    let at = output_offset(row, slot);
                    let direct = out.get(at..at + HIDDEN).ok_or(leleka_cuda_driver::Error::InvalidQwenShape)?;
                    differing += direct.iter().zip(&values[i * HIDDEN..(i + 1) * HIDDEN]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    compared += 1;
                }
            }
            Ok(())
        });
        sink_result(read, failure)?;
        self.crosscheck.groups += 1;
        self.crosscheck.rows += compared as u64;
        if differing != 0 {
            eprintln!("CROSSCHECK cpu pool: {differing} floats differ in a group of {} experts", plan.len());
            return Err(Error::IdentityMismatch);
        }
        if self.crosscheck.groups % 48 == 0 {
            eprintln!("CROSSCHECK cpu pool: {} groups, {} expert rows bit-identical (direct vs legacy)", self.crosscheck.groups, self.crosscheck.rows);
        }
        Ok(())
    }
}

impl Drop for DirectTier {
    fn drop(&mut self) {
        if let Some(lookahead) = &self.lookahead {
            let s = lookahead.stats();
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "leleka-serve router lookahead: {} layers submitted, {} skipped, {} experts warmed, {:.1} ms busy",
                s.submitted.load(Relaxed), s.skipped.load(Relaxed), s.predicted.load(Relaxed), s.busy_us.load(Relaxed) as f64 / 1e3
            );
        }
    }
}

/// `LELEKA_CPU_ADMIT_EAGER=off` keeps admission at an expert's first use (A/B control); default: every expert at open.
fn admit_eager() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("LELEKA_CPU_ADMIT_EAGER").as_deref(), Ok("off" | "0")))
}

fn sink_result(written: leleka_cuda_driver::Result<()>, failure: Option<Error>) -> Result<()> {
    match (written, failure) {
        (Ok(()), None) => Ok(()),
        (_, Some(error)) => Err(error),
        (Err(_), None) => Err(Error::CudaExecution),
    }
}

fn native_cpu_error(error: leleka_native_cpu_expert::Error) -> super::cpu_expert_miss::CpuMissError {
    use super::cpu_expert_miss::CpuMissError as C;
    use leleka_native_cpu_expert::Error as E;
    match error {
        E::Shape => C::Shape,
        E::Unsupported => C::Unsupported,
        E::Allocation | E::BudgetExceeded => C::Allocation,
        E::NonFinite => C::NonFinite,
        E::NativeFailure | E::Closed => C::NativeFailure,
    }
}

fn selection(ids: &[i32], row: usize) -> Result<[u32; TOP_K]> {
    let slice = ids.get(row * TOP_K..(row + 1) * TOP_K).ok_or(Error::InvalidDimension)?;
    let mut selected = [0u32; TOP_K];
    for (out, &id) in selected.iter_mut().zip(slice) {
        *out = u32::try_from(id).map_err(|_| Error::InvalidExpert)?;
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(rows: &[[i32; TOP_K]]) -> Vec<i32> {
        rows.iter().flatten().copied().collect()
    }

    #[test]
    fn every_pair_is_planned_exactly_once_and_experts_keep_first_use_order() {
        let a = [5, 1, 9, 2, 3, 4, 6, 7, 8, 0];
        let b = [9, 5, 11, 12, 13, 14, 15, 16, 17, 18];
        let plan = plan_experts(&ids(&[a, b]), 2).unwrap();
        assert_eq!(plan[0], ExpertJob { expert: 5, pairs: vec![(0, 0), (1, 1)] });
        assert_eq!(plan[1], ExpertJob { expert: 1, pairs: vec![(0, 1)] });
        assert_eq!(plan[2], ExpertJob { expert: 9, pairs: vec![(0, 2), (1, 0)] });
        let total: usize = plan.iter().map(|j| j.pairs.len()).sum();
        assert_eq!(total, 20);
        let mut all: Vec<_> = plan.iter().flat_map(|j| j.pairs.iter().copied()).collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 20);
        // distinct experts: 10 + 8 new in row 1 (9 and 5 shared)
        assert_eq!(plan.len(), 18);
    }

    #[test]
    fn a_mask_leaves_the_gpu_entries_out_but_still_validates_them() {
        let a = [5, 1, 9, 2, 3, 4, 6, 7, 8, 0];
        let b = [9, 5, 11, 12, 13, 14, 15, 16, 17, 18];
        let mut include = vec![true; 20];
        // expert 5 on the GPU in both rows, expert 9 only in row 0
        include[0] = false;
        include[11] = false;
        include[2] = false;
        let plan = plan_experts_where(&ids(&[a, b]), 2, Some(&include)).unwrap();
        assert!(plan.iter().all(|j| j.expert != 5));
        assert_eq!(plan.iter().find(|j| j.expert == 9).unwrap().pairs, vec![(1, 0)]);
        assert_eq!(plan.iter().map(|j| j.pairs.len()).sum::<usize>(), 17);
        // a repeat is refused even inside a masked entry
        let mut bad = a;
        bad[1] = 5;
        assert_eq!(plan_experts_where(&ids(&[bad]), 1, Some(&[false; 10])), Err(Error::InvalidExpert));
        assert_eq!(plan_experts_where(&ids(&[a]), 1, Some(&[true; 9])), Err(Error::InvalidDimension));
    }

    #[test]
    fn invalid_router_output_is_refused_not_repaired() {
        let good = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(plan_experts(&ids(&[good]), 0), Err(Error::InvalidDimension));
        assert_eq!(plan_experts(&good, 2), Err(Error::InvalidDimension));
        assert_eq!(plan_experts(&vec![0; 90], 9), Err(Error::InvalidDimension));
        let mut out_of_range = good;
        out_of_range[3] = 512;
        assert_eq!(plan_experts(&ids(&[out_of_range]), 1), Err(Error::InvalidExpert));
        out_of_range[3] = -1;
        assert_eq!(plan_experts(&ids(&[out_of_range]), 1), Err(Error::InvalidExpert));
        let mut repeated = good;
        repeated[9] = 0;
        assert_eq!(plan_experts(&ids(&[repeated]), 1), Err(Error::InvalidExpert));
    }

    #[test]
    fn scatter_writes_each_slot_at_the_documented_offset_and_nothing_else() {
        let rows = 3;
        let mut out = vec![-1.0f32; rows * TOP_K * HIDDEN];
        let job = ExpertJob { expert: 7, pairs: vec![(0, 4), (2, 9)] };
        let mut values = vec![0.0f32; 2 * HIDDEN];
        values[..HIDDEN].fill(1.0);
        values[HIDDEN..].fill(2.0);
        scatter(&mut out, &job, &values).unwrap();
        for row in 0..rows {
            for slot in 0..TOP_K {
                let at = output_offset(row, slot);
                let want = match (row, slot) {
                    (0, 4) => 1.0,
                    (2, 9) => 2.0,
                    _ => -1.0,
                };
                assert!(out[at..at + HIDDEN].iter().all(|&v| v == want), "slot ({row},{slot})");
            }
        }
        assert_eq!(output_offset(1, 3), (TOP_K + 3) * HIDDEN);
        // wrong value count / out-of-window pair
        assert_eq!(scatter(&mut out, &job, &values[..HIDDEN]), Err(Error::InvalidDimension));
        let far = ExpertJob { expert: 1, pairs: vec![(rows, 0)] };
        assert_eq!(scatter(&mut out, &far, &values[..HIDDEN]), Err(Error::InvalidDimension));
    }

    #[test]
    fn selection_rejects_negative_ids_and_short_rows() {
        let good = ids(&[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]);
        assert_eq!(selection(&good, 0), Ok([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]));
        assert_eq!(selection(&good, 1), Err(Error::InvalidDimension));
        let mut bad = good.clone();
        bad[2] = -3;
        assert_eq!(selection(&bad, 0), Err(Error::InvalidExpert));
    }
}
