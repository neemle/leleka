//! Steps of `CpuExpertPool::run_direct`, moved out of it by STRA-338 (size): each helper does one step of the group in
//! the
//! order `run_direct` ran it.

#[allow(unused_imports)]
use super::*;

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

/// Zero the entries the GPU tier owns and compute the rest of the group in place; the sink's result and the failure it
/// saw.
pub(super) fn compute_into_sink(
    pool: &mut DirectCpuPool,
    sink: &mut OriginalVerifyCpuSink<'_, '_>,
    rows: &OriginalVerifyCpuRows<'_>,
    include: Option<&[bool]>,
    work: (&[BorrowedExpert<'_>], Option<(GateUpFormat, DownFormat)>),
) -> (leleka_cuda_driver::Result<()>, Option<Error>) {
    let (experts, formats) = work;
    let count = rows.ids.len() / TOP_K;
    let mut failure = None;
    let written = sink.with_output(|out| {
        if out.len() != count * TOP_K * HIDDEN {
            failure = Some(Error::InvalidDimension);
            return Err(leleka_cuda_driver::Error::InvalidQwenShape);
        }
        let zero_span = super::super::original_serve_profile::span("cpu.zero");
        zero_unselected(out, include);
        drop(zero_span);
        let _compute_span = super::super::original_serve_profile::span("cpu.compute");
        if let Some(formats) = formats {
            if let Err(error) = compute_chunks(pool, (rows, experts), formats, out) {
                failure = Some(error);
                return Err(leleka_cuda_driver::Error::InvalidQwenShape);
            }
        }
        Ok(())
    });
    (written, failure)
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
            use_pass: self.prefetch.decide(prefetch_off_file_exists()),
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

    /// The pool's stage timings of the group, and the prefetch policy's measurement when the group ran over a mapped
    /// source.
    pub(super) fn finish_group(&mut self, record: Option<bool>, group: (std::time::Instant, usize)) {
        if let Some(stages) = self.pool.take_timing() {
            for (name, ms) in leleka_native_cpu_expert::POOL_TIMING_NAMES.iter().copied().zip(stages) {
                super::super::original_serve_profile::add(name, ms);
            }
        }
        let (started, groups) = group;
        if let Some(use_pass) = record.filter(|_| groups > 0) {
            self.prefetch.record(use_pass, started.elapsed().as_secs_f64() * 1e3 / groups as f64);
            if let Some(line) = self.prefetch.status_line() {
                eprintln!("{line}");
            }
        }
    }
}
