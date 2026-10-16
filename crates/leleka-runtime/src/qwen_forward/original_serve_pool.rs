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
    cpu_expert_miss::{runtime_error, CpuMissWorkspace},
    input::binding_error,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MoeMatrixRole};
use leleka_cuda_driver::{OriginalGpuStream, OriginalVerifyCpuRows, OriginalVerifyCpuSink};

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
    pub(in crate::qwen_forward) const NAMES: [&str; 10] =
        ["pool", "gpu_split", "plan", "prepare", "start", "join", "validate", "scatter", "experts", "entries"];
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
    thread_local! { static SUMS: Cell<[f64; 10]> = const { Cell::new([0.0; 10]) }; }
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
    pub(in crate::qwen_forward) fn take() -> [f64; 10] {
        SUMS.with(|s| s.replace([0.0; 10]))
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

/// The all-CPU expert tier over the pinned model's mapped routed weights.
pub(in crate::qwen_forward) struct CpuExpertPool<'a> {
    binding: &'a ModelBinding,
    cpu: CpuMissWorkspace,
}
impl<'a> CpuExpertPool<'a> {
    pub(in crate::qwen_forward) fn new(binding: &'a ModelBinding, workers: i32) -> Result<Self> {
        if binding.expert_count() != EXPERTS as u32 || binding.expert_used_count() != TOP_K as u32 {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self { binding, cpu: CpuMissWorkspace::new(binding, workers).map_err(runtime_error)? })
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
        let binding = self.binding;
        let layer = rows.layer as u32;
        let mut clock = window_trace::now();
        let plan = plan_experts_where(rows.ids, count, include)?;
        window_trace::lap(window_trace::PLAN, &mut clock);
        window_trace::add(window_trace::EXPERTS, plan.len() as f64);
        window_trace::add(window_trace::ENTRIES, plan.iter().map(|j| j.pairs.len()).sum::<usize>() as f64);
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
                    let prepared = self.cpu.prepare_scoped(binding, source, 0, &inputs).map_err(runtime_error)?;
                    source.finish().map_err(binding_error)?;
                    Ok(prepared)
                })?;
                jobs.push(prepared);
            }
            window_trace::lap(window_trace::PREPARE, &mut clock);
            let pending = self.cpu.start(jobs, BATCH_ALLOWANCE).map_err(runtime_error)?;
            window_trace::lap(window_trace::START, &mut clock);
            let completed = pending.join().map_err(runtime_error)?;
            window_trace::lap(window_trace::JOIN, &mut clock);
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
            window_trace::lap(window_trace::VALIDATE, &mut clock);
        }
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
        match (written, failure) {
            (Ok(()), None) => Ok(()),
            (_, Some(error)) => Err(error),
            (Err(_), None) => Err(Error::CudaExecution),
        }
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
