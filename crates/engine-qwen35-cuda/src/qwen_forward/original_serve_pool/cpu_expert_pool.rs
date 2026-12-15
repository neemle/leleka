//! CpuExpertPool: computing one group of routed experts on the CPU (admission of the rows, planning, the direct
//! dispatch and the legacy per-expert batches) and writing every slot of the mapped sink, zeros for entries it skips.
//! The legacy path re-validates each finished job against a re-opened source and can be compared bit for bit.

use super::{
    BATCH_ALLOWANCE, ComputeSample, CpuExpertPool, CpuMissWorkspace, Error, ExpertJob, GroupTraceInfo, GroupWork,
    HIDDEN, JOBS_PER_BATCH, ModelBinding, MoeMatrixRole, OriginalVerifyCpuRows, OriginalVerifyCpuSink,
    ResidentExpertBankSpan, Result, TOP_K, binding_error, borrow_experts, compute_into_sink, group_formats,
    output_offset, plan_experts_where, runtime_error, scatter, selection, sink_result, window_trace,
};
use crate::qwen_forward::contract::Stage;

/// A finished legacy job: the entry index and the output row it produced.
type LegacyResult = (usize, Box<[f32]>);
/// The finished legacy jobs of one batch.
type LegacyResults = Vec<LegacyResult>;

/// One group of CPU expert entries: its input rows, the sink their outputs are written to and which entries the CPU
/// owns (`None`: all).
pub(super) struct CpuGroup<'a, 'r, 'b, 'c> {
    rows: &'a OriginalVerifyCpuRows<'r>,
    sink: &'a mut OriginalVerifyCpuSink<'b, 'c>,
    include: Option<&'a [bool]>,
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
        if self.direct.is_none() && self.legacy.is_none() {
            return self.run_without_native_kernels(&rows, sink, include);
        }
        let count = rows.ids.len() / TOP_K;
        Self::admit_rows(&rows, count)?;
        let mut clock = window_trace::now();
        let plan = Self::plan_group(&rows, count, include, &mut clock)?;
        if self.direct.is_some() {
            self.run_direct(CpuGroup { rows: &rows, sink: &mut *sink, include }, &plan, &mut clock)?;
            if self.legacy.is_some() {
                let results = self.legacy_results(&rows, &plan, &mut clock)?;
                return self.compare(sink, &plan, &results);
            }
            return Ok(());
        }
        let results = self.legacy_results(&rows, &plan, &mut clock)?;
        let (written, failure) = scatter_legacy(sink, count, include, (&plan, &results));
        window_trace::lap(window_trace::SCATTER, &mut clock);
        sink_result(written, failure)
    }
    /// A group of a model without native CPU expert kernels: every entry must belong to the GPU tiers (`include`
    /// marks none), and the sink's destination is zeroed, as expert_source.cpp does for entries it does not compute.
    /// An entry the CPU would own has no kernel to run on: `Unsupported(MoeExpert)`.
    fn run_without_native_kernels(
        &self,
        rows: &OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, '_>,
        include: Option<&[bool]>,
    ) -> Result<()> {
        let shape = self.shape;
        let entries = rows.ids.len();
        if entries == 0
            || entries.rem_euclid(shape.selected) != 0
            || rows.layer >= shape.layers
            || rows.activation.len() != entries / shape.selected * shape.n
            || rows.route_weights.len() != entries
            || include.is_some_and(|mask| mask.len() != entries)
        {
            return Err(Error::InvalidDimension);
        }
        if include.is_none_or(|mask| mask.iter().any(|&cpu| cpu)) {
            return Err(Error::Unsupported(Stage::MoeExpert));
        }
        let written = sink.with_output(|out| {
            if out.len() != entries * shape.n {
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
            out.fill(0.0);
            Ok(())
        });
        sink_result(written, None)
    }
    fn admit_rows(rows: &OriginalVerifyCpuRows<'_>, count: usize) -> Result<()> {
        if rows.layer >= 48
            || rows.activation.len() != count * HIDDEN
            || rows.ids.len() != count * TOP_K
            || rows.route_weights.len() != count * TOP_K
        {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn plan_group(
        rows: &OriginalVerifyCpuRows<'_>,
        count: usize,
        include: Option<&[bool]>,
        clock: &mut Option<std::time::Instant>,
    ) -> Result<Vec<ExpertJob>> {
        let plan_span = super::super::original_serve_profile::span("cpu.plan");
        let plan = plan_experts_where(rows.ids, count, include)?;
        drop(plan_span);
        window_trace::lap(window_trace::PLAN, clock);
        window_trace::add(window_trace::EXPERTS, plan.len() as f64);
        window_trace::add(window_trace::ENTRIES, plan.iter().map(|j| j.pairs.len()).sum::<usize>() as f64);
        Ok(plan)
    }

    /// The direct path: per expert one source scope (`admitted_expert`), then the whole group in one
    /// synchronous dispatch writing every computed row in place.
    pub(super) fn run_direct(
        &mut self,
        entries: CpuGroup<'_, '_, '_, '_>,
        plan: &[ExpertJob],
        clock: &mut Option<std::time::Instant>,
    ) -> Result<()> {
        let CpuGroup { rows, sink, include } = entries;
        let binding = self.binding;
        let tier = self.direct.as_mut().ok_or(Error::IdentityMismatch)?;
        let (opened, group) = tier.open_for_group(binding, rows, plan)?;
        let formats = group_formats(&opened)?;
        let experts = borrow_experts(plan, &opened)?;
        window_trace::lap(window_trace::PREPARE, clock);
        window_trace::add(window_trace::PREPARE, -group.fetch_ms);
        window_trace::add(window_trace::FETCH, group.fetch_ms);
        let sink_span = super::super::original_serve_profile::span("cpu.sink");
        let work = GroupWork { experts: &experts, formats, opened_at: group.started };
        let (written, failure, pool_time) = compute_into_sink(&mut tier.pool, sink, rows, include, work);
        self.last_group = ComputeSample { elapsed: pool_time, experts: plan.len() };
        window_trace::lap(window_trace::JOIN, clock);
        drop(sink_span);
        let record = (group.any_mapped && failure.is_none() && !plan.is_empty()).then_some(group.use_pass);
        let entries = plan.iter().map(|j| j.pairs.len()).sum();
        let info = GroupTraceInfo { layer: rows.layer, tokens: rows.ids.len() / TOP_K, entries, wall: pool_time };
        tier.finish_group(record, (group.started, plan.len()), &info);
        sink_result(written, failure)
    }

    /// The worker pool's time and expert count of the last direct group (zero before one ran).
    pub(in crate::qwen_forward) fn last_group_sample(&self) -> ComputeSample {
        self.last_group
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
    pub(in crate::qwen_forward) fn admitted_spans(
        &mut self,
        layer: u32,
        experts: &[u32],
    ) -> Option<Result<Vec<[ResidentExpertBankSpan; 3]>>> {
        let binding = self.binding;
        let tier = self.direct.as_mut()?;
        Some(
            tier.open_group(binding, layer, experts, |_, _| Ok(()))
                .map(|opened| opened.into_iter().map(|(spans, _, _)| spans).collect()),
        )
    }

    /// The legacy path's results: owned copies, batches of `JOBS_PER_BATCH` joined in turn, every result
    /// re-validated against a re-opened source. `(plan index, rows)` for the caller to scatter.
    pub(super) fn legacy_results(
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
            let base = batch_index * JOBS_PER_BATCH;
            legacy_batch(cpu, binding, (rows, layer), (batch, base), (clock, &mut results))?;
        }
        Ok(results)
    }

    /// Crosscheck: the direct rows already in the destination against the legacy rows, bit for bit.
    pub(super) fn compare(
        &mut self,
        sink: &mut OriginalVerifyCpuSink<'_, '_>,
        plan: &[ExpertJob],
        results: &[(usize, Box<[f32]>)],
    ) -> Result<()> {
        let mut differing = 0usize;
        let mut compared = 0usize;
        let mut failure = None;
        let read =
            sink.with_output(|out| compare_rows(out, (plan, results), &mut failure, (&mut differing, &mut compared)));
        sink_result(read, failure)?;
        self.crosscheck.groups += 1;
        self.crosscheck.rows += compared as u64;
        if differing != 0 {
            eprintln!("CROSSCHECK cpu pool: {differing} floats differ in a group of {} experts", plan.len());
            return Err(Error::IdentityMismatch);
        }
        if self.crosscheck.groups.is_multiple_of(48) {
            eprintln!(
                "CROSSCHECK cpu pool: {} groups, {} expert rows bit-identical (direct vs legacy)",
                self.crosscheck.groups, self.crosscheck.rows
            );
        }
        Ok(())
    }
}

/// One legacy batch: prepared, started, joined and every finished job re-validated before its rows are kept.
fn legacy_batch(
    cpu: &mut CpuMissWorkspace,
    binding: &ModelBinding,
    (rows, layer): (&OriginalVerifyCpuRows<'_>, u32),
    (batch, base): (&[ExpertJob], usize),
    (clock, results): (&mut Option<std::time::Instant>, &mut LegacyResults),
) -> Result<()> {
    let jobs = prepare_legacy_jobs(cpu, binding, (rows, layer), batch)?;
    window_trace::lap(window_trace::PREPARE, clock);
    let pending = cpu.start(jobs, BATCH_ALLOWANCE).map_err(runtime_error)?;
    window_trace::lap(window_trace::START, clock);
    let completed = pending.join().map_err(runtime_error)?;
    window_trace::lap(window_trace::JOIN, clock);
    if completed.len() != batch.len() {
        return Err(Error::IdentityMismatch);
    }
    for (k, (done, job)) in completed.into_iter().zip(batch).enumerate() {
        validate_legacy_job(binding, (rows, layer), &done, job)?;
        results.push((base + k, done.into_values()));
    }
    window_trace::lap(window_trace::VALIDATE, clock);
    Ok(())
}
fn prepare_legacy_jobs(
    cpu: &mut CpuMissWorkspace,
    binding: &ModelBinding,
    (rows, layer): (&OriginalVerifyCpuRows<'_>, u32),
    batch: &[ExpertJob],
) -> Result<Vec<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>> {
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(batch.len()).map_err(|_| Error::InputAllocation)?;
    for job in batch {
        let (first_row, first_slot) = job.pairs[0];
        let selected = selection(rows.ids, first_row)?;
        let weights = binding.moe_expert_weights(layer, &selected).map_err(binding_error)?;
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
    Ok(jobs)
}
/// Re-open the source and require the finished rows to belong to exactly this expert's
/// gate/up/down descriptors before they may reach the window.
fn validate_legacy_job(
    binding: &ModelBinding,
    (rows, layer): (&OriginalVerifyCpuRows<'_>, u32),
    done: &crate::qwen_forward::cpu_expert_miss::CpuMissRows,
    job: &ExpertJob,
) -> Result<()> {
    let (first_row, first_slot) = job.pairs[0];
    let weights = binding.moe_expert_weights(layer, &selection(rows.ids, first_row)?).map_err(binding_error)?;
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
    })
}
fn compare_rows(
    out: &[f32],
    (plan, results): (&[ExpertJob], &[LegacyResult]),
    failure: &mut Option<Error>,
    (differing, compared): (&mut usize, &mut usize),
) -> leleka_cuda_driver::Result<()> {
    for (job_index, values) in results {
        let job = &plan[*job_index];
        if values.len() != job.pairs.len() * HIDDEN {
            *failure = Some(Error::InvalidDimension);
            return Err(leleka_cuda_driver::Error::InvalidQwenShape);
        }
        for (i, &(row, slot)) in job.pairs.iter().enumerate() {
            let at = output_offset(row, slot);
            let direct = out.get(at..at + HIDDEN).ok_or(leleka_cuda_driver::Error::InvalidQwenShape)?;
            *differing += direct
                .iter()
                .zip(&values[i * HIDDEN..(i + 1) * HIDDEN])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            *compared += 1;
        }
    }
    Ok(())
}
/// The legacy results written into the mapped destination: every unselected entry zeroed, every computed one scattered.
fn scatter_legacy(
    sink: &mut OriginalVerifyCpuSink<'_, '_>,
    count: usize,
    include: Option<&[bool]>,
    (plan, results): (&[ExpertJob], &[LegacyResult]),
) -> (leleka_cuda_driver::Result<()>, Option<Error>) {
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
        for (job_index, values) in results {
            if let Err(error) = scatter(out, &plan[*job_index], values) {
                failure = Some(error);
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
        }
        Ok(())
    });
    (written, failure)
}
