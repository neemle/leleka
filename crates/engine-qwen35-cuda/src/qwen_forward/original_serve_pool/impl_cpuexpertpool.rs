//! Moved out of the parent module by STRA-338: impl CpuExpertPool.

#[allow(unused_imports)]
use super::*;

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
        let plan_span = super::super::original_serve_profile::span("cpu.plan");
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
    pub(super) fn run_direct(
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
        let open_span = super::super::original_serve_profile::span("cpu.open");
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
                    refs.push(BorrowedExpert {
                        gate: spans[0].bytes(),
                        up: spans[1].bytes(),
                        down: spans[2].bytes(),
                        pairs: &[],
                    });
                }
                for chunk in refs.chunks(leleka_native_cpu_expert::MAX_JOBS) {
                    pool.prefetch(gu, down, chunk).map_err(|e| runtime_error(native_cpu_error(e)))?;
                }
                fetch_ms = started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        })?;
        drop(open_span);
        if tier.lookahead_enabled
            && tier.lookahead.is_none()
            && opened.iter().any(|(s, _, _)| s.iter().any(ResidentExpertBankSpan::file_mapped))
        {
            // Once: the routers' BF16 host copies and the bank layout of every layer, then the thread.
            tier.lookahead_enabled = false;
            match tier.start_lookahead(binding) {
                Ok(lookahead) => {
                    eprintln!(
                        "leleka-serve cpu expert pool: router lookahead on (mapped experts, LELEKA_CPU_POOL_LOOKAHEAD=on)"
                    );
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
            experts.push(BorrowedExpert {
                gate: spans[0].bytes(),
                up: spans[1].bytes(),
                down: spans[2].bytes(),
                pairs: &job.pairs,
            });
        }
        window_trace::lap(window_trace::PREPARE, clock);
        window_trace::add(window_trace::PREPARE, -fetch_ms);
        window_trace::add(window_trace::FETCH, fetch_ms);
        let mut failure = None;
        let sink_span = super::super::original_serve_profile::span("cpu.sink");
        let written = sink.with_output(|out| {
            if out.len() != count * TOP_K * HIDDEN {
                failure = Some(Error::InvalidDimension);
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
            let zero_span = super::super::original_serve_profile::span("cpu.zero");
            if let Some(mask) = include {
                for (entry, _) in mask.iter().enumerate().filter(|(_, computed)| !**computed) {
                    out[entry * HIDDEN..(entry + 1) * HIDDEN].fill(0.0);
                }
            }
            drop(zero_span);
            let _compute_span = super::super::original_serve_profile::span("cpu.compute");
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
                super::super::original_serve_profile::add(name, ms);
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
                let weights =
                    binding.moe_expert_weights(layer, selection(rows.ids, first_row)?).map_err(binding_error)?;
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
    pub(super) fn compare(
        &mut self,
        sink: &mut OriginalVerifyCpuSink<'_, '_>,
        plan: &[ExpertJob],
        results: &[(usize, Box<[f32]>)],
    ) -> Result<()> {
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
                    differing += direct
                        .iter()
                        .zip(&values[i * HIDDEN..(i + 1) * HIDDEN])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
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
            eprintln!(
                "CROSSCHECK cpu pool: {} groups, {} expert rows bit-identical (direct vs legacy)",
                self.crosscheck.groups, self.crosscheck.rows
            );
        }
        Ok(())
    }
}
