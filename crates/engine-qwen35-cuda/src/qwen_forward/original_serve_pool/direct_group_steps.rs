//! The steps of `CpuExpertPool::run_direct`: plan the expert ids, prefetch, borrow the experts, compute the chunks into
//! the sink. Separate from the pool so that one group's life from plan to sink reads in one place.

use super::{
    BorrowedExpert, BorrowedGroup, DirectCpuPool, DirectTier, DownFormat, Error, ExpertJob, GateUpFormat,
    GroupTraceInfo, HIDDEN, ModelBinding, Opened, OriginalVerifyCpuRows, OriginalVerifyCpuSink, ResidentExpertBankSpan,
    Result, TOP_K, native_cpu_error, prefetch_off_file_exists, runtime_error, window_trace,
};

/// The experts of the plan as ids for `open_group`.
pub(super) fn plan_expert_ids(plan: &[ExpertJob]) -> Result<Vec<u32>> {
    let mut ids: Vec<u32> = Vec::new();
    ids.try_reserve_exact(plan.len()).map_err(|_| Error::InputAllocation)?;
    for job in plan {
        ids.push(u32::try_from(job.expert).map_err(|_| Error::InvalidExpert)?);
    }
    Ok(ids)
}

/// The file-mapped source (the Original's --mmap-experts): every page of the group's experts is
/// advised and faulted in on all workers at once, before the admission scans and the compute.
/// Returns the milliseconds the pass took.
pub(super) fn prefetch_group(
    pool: &mut DirectCpuPool,
    opened: &[Opened],
    formats: (GateUpFormat, DownFormat),
) -> Result<f64> {
    let (gu, down) = formats;
    let started = window_trace::now();
    let mut refs: Vec<BorrowedExpert<'_>> = Vec::new();
    refs.try_reserve_exact(opened.len()).map_err(|_| Error::InputAllocation)?;
    for (spans, _, _) in opened {
        refs.push(BorrowedExpert { gate: spans[0].bytes(), up: spans[1].bytes(), down: spans[2].bytes(), pairs: &[] });
    }
    for chunk in refs.chunks(leleka_native_cpu_expert::MAX_JOBS) {
        pool.prefetch(gu, down, chunk).map_err(|e| runtime_error(native_cpu_error(e)))?;
    }
    Ok(started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3))
}

/// The one gate/up and down format of the group; experts of different formats are refused.
pub(super) fn group_formats(opened: &[Opened]) -> Result<Option<(GateUpFormat, DownFormat)>> {
    let mut formats = None;
    for (_, format, _) in opened {
        if *formats.get_or_insert(*format) != *format {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(formats)
}

/// The group's experts as borrowed rows over the opened spans.
pub(super) fn borrow_experts<'p>(plan: &'p [ExpertJob], opened: &'p [Opened]) -> Result<Vec<BorrowedExpert<'p>>> {
    let mut experts: Vec<BorrowedExpert<'_>> = Vec::new();
    experts.try_reserve_exact(plan.len()).map_err(|_| Error::InputAllocation)?;
    for (job, (spans, _, _)) in plan.iter().zip(opened) {
        experts.push(BorrowedExpert {
            gate: spans[0].bytes(),
            up: spans[1].bytes(),
            down: spans[2].bytes(),
            pairs: &job.pairs,
        });
    }
    Ok(experts)
}

/// One group's work for the worker pool: its experts, their one format, and the instant the group was opened (the
/// clock the pool's time is read from).
pub(super) struct GroupWork<'e, 'b> {
    pub(super) experts: &'e [BorrowedExpert<'b>],
    pub(super) formats: Option<(GateUpFormat, DownFormat)>,
    pub(super) opened_at: std::time::Instant,
}

/// Zero the entries the GPU tier owns and compute the rest of the group in place; the sink's result, the failure it
/// saw and the wall time of the worker pool's dispatch (without the zeroing).
pub(super) fn compute_into_sink(
    pool: &mut DirectCpuPool,
    sink: &mut OriginalVerifyCpuSink<'_, '_>,
    rows: &OriginalVerifyCpuRows<'_>,
    include: Option<&[bool]>,
    work: GroupWork<'_, '_>,
) -> (leleka_cuda_driver::Result<()>, Option<Error>, std::time::Duration) {
    let count = rows.ids.len() / TOP_K;
    let mut failure = None;
    let mut pool_time = std::time::Duration::ZERO;
    let written = sink.with_output(|out| {
        if out.len() != count * TOP_K * HIDDEN {
            failure = Some(Error::InvalidDimension);
            return Err(leleka_cuda_driver::Error::InvalidQwenShape);
        }
        let zero_span = super::super::original_serve_profile::span("cpu.zero");
        zero_unselected(out, include);
        drop(zero_span);
        let _compute_span = super::super::original_serve_profile::span("cpu.compute");
        let (computed, took) = compute_timed(pool, (rows, &work), out);
        pool_time = took;
        if let Err(error) = computed {
            failure = Some(error);
            return Err(leleka_cuda_driver::Error::InvalidQwenShape);
        }
        Ok(())
    });
    (written, failure, pool_time)
}

/// `compute_chunks` over the group's experts and the wall time it took (zero when the group holds none).
fn compute_timed(
    pool: &mut DirectCpuPool,
    (rows, work): (&OriginalVerifyCpuRows<'_>, &GroupWork<'_, '_>),
    out: &mut [f32],
) -> (std::result::Result<(), Error>, std::time::Duration) {
    let Some(formats) = work.formats else { return (Ok(()), std::time::Duration::ZERO) };
    let before = work.opened_at.elapsed();
    let computed = compute_chunks(pool, (rows, work.experts), formats, out);
    (computed, work.opened_at.elapsed().saturating_sub(before))
}

/// The entries the GPU tier owns (`include` false) read as zeros.
fn zero_unselected(out: &mut [f32], include: Option<&[bool]>) {
    if let Some(mask) = include {
        for (entry, _) in mask.iter().enumerate().filter(|(_, computed)| !**computed) {
            out[entry * HIDDEN..(entry + 1) * HIDDEN].fill(0.0);
        }
    }
}

/// At most 80 distinct experts per group, so one dispatch (MAX_JOBS is 96).
fn compute_chunks(
    pool: &mut DirectCpuPool,
    work: (&OriginalVerifyCpuRows<'_>, &[BorrowedExpert<'_>]),
    formats: (GateUpFormat, DownFormat),
    out: &mut [f32],
) -> std::result::Result<(), Error> {
    let (rows, experts) = work;
    let (gu, down) = formats;
    for chunk in experts.chunks(leleka_native_cpu_expert::MAX_JOBS) {
        let group = BorrowedGroup { tokens: rows.activation, experts: chunk, stride: TOP_K };
        pool.compute_group(gu, down, &group, out).map_err(|e| runtime_error(native_cpu_error(e)))?;
    }
    Ok(())
}

/// What opening a group measured: the prefetch time, whether a mapped source was involved and the policy's verdict.
pub(super) struct GroupOpen {
    pub(super) fetch_ms: f64,
    pub(super) any_mapped: bool,
    pub(super) use_pass: bool,
    pub(super) started: std::time::Instant,
}

impl GroupOpen {
    /// Between the opening and the admission of a group: a mapped source gets its page-touch pass when the policy
    /// wants it.
    fn note_opened(&mut self, pool: &mut DirectCpuPool, opened: &[Opened], use_pass: bool) -> Result<()> {
        let mapped = opened.iter().any(|(spans, _, _)| spans.iter().any(ResidentExpertBankSpan::file_mapped));
        let Some(&(_, formats, _)) = opened.first() else { return Ok(()) };
        self.any_mapped |= mapped;
        if mapped && use_pass {
            self.fetch_ms = prefetch_group(pool, opened, formats)?;
        }
        Ok(())
    }
}

impl DirectTier {
    /// Tell the router lookahead what the VRAM tier holds, then open every expert of the plan's group (with the
    /// prefetch pass over a mapped source) and start the lookahead once.
    pub(super) fn open_for_group(
        &mut self,
        binding: &ModelBinding,
        rows: &OriginalVerifyCpuRows<'_>,
        plan: &[ExpertJob],
    ) -> Result<(Vec<Opened>, GroupOpen)> {
        if let Some(lookahead) = &self.lookahead {
            let resident = &self.next_resident;
            lookahead.submit(rows.layer, rows.activation, |e| resident[e]);
        }
        self.next_resident.fill(false);
        let ids = plan_expert_ids(plan)?;
        let mut open = GroupOpen {
            fetch_ms: 0.0,
            any_mapped: false,
            use_pass: self.prefetch.decide(prefetch_off_file_exists(binding.settings())),
            started: std::time::Instant::now(),
        };
        let open_span = super::super::original_serve_profile::span("cpu.open");
        let use_pass = open.use_pass;
        let opened =
            self.open_group(binding, rows.layer as u32, &ids, |pool, opened| open.note_opened(pool, opened, use_pass))?;
        drop(open_span);
        self.start_lookahead_once(binding, &opened);
        Ok((opened, open))
    }

    /// Once: the routers' BF16 host copies and the bank layout of every layer, then the thread.
    pub(super) fn start_lookahead_once(&mut self, binding: &ModelBinding, opened: &[Opened]) {
        if self.lookahead_enabled
            && self.lookahead.is_none()
            && opened.iter().any(|(s, _, _)| s.iter().any(ResidentExpertBankSpan::file_mapped))
        {
            self.lookahead_enabled = false;
            match self.start_lookahead(binding) {
                Ok(lookahead) => {
                    eprintln!(
                        "leleka-serve cpu expert pool: router lookahead on \
                         (mapped experts, LELEKA_CPU_POOL_LOOKAHEAD=on)"
                    );
                    self.lookahead = Some(lookahead);
                }
                Err(e) => eprintln!("leleka-serve cpu expert pool: WARNING: router lookahead not started ({e:?})"),
            }
        }
    }

    /// `LELEKA_POOL_TIMING=layers`: the per-phase thread times of the group the pool just computed, as one log line.
    fn emit_layer_trace(
        &mut self,
        info: &GroupTraceInfo,
        experts: usize,
        stages: Option<[f64; leleka_native_cpu_expert::POOL_TIMING_STAGES]>,
    ) {
        let phases = self.pool.take_trace();
        if phases.is_empty() {
            return;
        }
        let size = super::pool_layer_trace::PoolSize { workers: self.pool.workers(), experts };
        eprintln!("{}", super::pool_layer_trace::line((info, &size), stages, &phases));
    }

    /// The pool's stage timings of the group, and the prefetch policy's measurement when the group ran over a mapped
    /// source.
    pub(super) fn finish_group(
        &mut self,
        record: Option<bool>,
        group: (std::time::Instant, usize),
        info: &GroupTraceInfo,
    ) {
        let stages = self.pool.take_timing();
        if let Some(stages) = stages {
            for (name, ms) in leleka_native_cpu_expert::POOL_TIMING_NAMES.iter().copied().zip(stages) {
                super::super::original_serve_profile::add(name, ms);
            }
        }
        self.emit_layer_trace(info, group.1, stages);
        let (started, groups) = group;
        if let Some(use_pass) = record.filter(|_| groups > 0) {
            self.prefetch.record(use_pass, started.elapsed().as_secs_f64() * 1e3 / groups as f64);
            if let Some(line) = self.prefetch.status_line() {
                eprintln!("{line}");
            }
        }
    }
}
