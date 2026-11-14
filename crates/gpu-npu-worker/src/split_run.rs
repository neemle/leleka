//! The two threads of a split prefill: the NPU part and the GPU part, run at the same time.

use super::{
    AtomicBool, AtomicU64, Duration, FirstPart, GpuPrefill, Instant, Model, ModelError, NpuPrefill, Ordering,
    PrefillJob, PrefillSpan, SecondPart,
};

/// One split prefill: the prompt tokens, where they are cut and what both parts read and write.
pub(super) struct SplitJob<'a> {
    pub(super) model: &'a Model,
    pub(super) tokens: &'a [u32],
    /// Tokens for the NPU part; the rest go to the GPU.
    pub(super) split: usize,
    pub(super) pos0: usize,
    pub(super) all_hidden: bool,
}

impl<'a> SplitJob<'a> {
    /// A job cutting `tokens` after `split` of them, the first at position `pos0`.
    pub(super) fn new(model: &'a Model, tokens: &'a [u32], (split, pos0): (usize, usize), all_hidden: bool) -> Self {
        Self {
            model,
            tokens,
            split,
            pos0,
            all_hidden,
        }
    }
}

/// What one part of a split prefill returns, and how long it took.
type PartOutcome = (Result<Option<Vec<f32>>, ModelError>, Duration);

/// Run the NPU part on its own thread and the GPU part on this one, at the same time.
pub(super) fn run_parts(
    (npu, gpu): (&mut NpuPrefill, &mut GpuPrefill),
    job: &SplitJob<'_>,
    (first, second): (&FirstPart<'_>, &SecondPart<'_>),
    progress: &mut impl FnMut(f64) -> bool,
) -> (PartOutcome, PartOutcome) {
    let stop = AtomicBool::new(false);
    // the NPU part's finished fraction, in millionths
    let npu_done = AtomicU64::new(0);
    std::thread::scope(|scope| {
        let npu_job = scope.spawn(|| run_npu_part(npu, job, first, &npu_done, &stop));
        let gpu_outcome = run_gpu_part(gpu, job, second, progress, (&npu_done, &stop));
        let npu_outcome = npu_job
            .join()
            .unwrap_or_else(|_| (Err(ModelError::Invalid("the NPU part panicked".into())), Duration::ZERO));
        (npu_outcome, gpu_outcome)
    })
}

/// The GPU part: the rest of the tokens; its progress is held back to the NPU part's, and a stop request or a
/// failure stops the NPU part.
fn run_gpu_part(
    gpu: &mut GpuPrefill,
    job: &SplitJob<'_>,
    second: &SecondPart<'_>,
    progress: &mut impl FnMut(f64) -> bool,
    (npu_done, stop): (&AtomicU64, &AtomicBool),
) -> PartOutcome {
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    let t = Instant::now();
    let part = PrefillJob {
        model: job.model,
        cache: second,
        span: PrefillSpan { tokens: &job.tokens[job.split..], pos0: job.pos0 + job.split },
        all_hidden: job.all_hidden,
    };
    let result = gpu.prefill_part(part, &mut |fraction| {
        let npu_fraction = npu_done.load(Ordering::Relaxed) as f64 / 1e6;
        let go_on = progress(fraction.min(npu_fraction));
        if !go_on {
            stop.store(true, Ordering::Relaxed);
        }
        go_on
    });
    let time = t.elapsed();
    if !matches!(result, Ok(Some(_))) {
        stop.store(true, Ordering::Relaxed);
    }
    (result, time)
}

/// The NPU part: the first tokens, announcing every stored layer; the hand-off is abandoned if it does not finish.
fn run_npu_part(
    npu: &mut NpuPrefill,
    job: &SplitJob<'_>,
    first: &FirstPart<'_>,
    npu_done: &AtomicU64,
    stop: &AtomicBool,
) -> PartOutcome {
    let t = Instant::now();
    let part = PrefillJob {
        model: job.model,
        cache: first,
        span: PrefillSpan { tokens: &job.tokens[..job.split], pos0: job.pos0 },
        all_hidden: job.all_hidden,
    };
    let result = npu.prefill_part(part, &mut |fraction| {
        npu_done.store((fraction * 1e6) as u64, Ordering::Relaxed);
        !stop.load(Ordering::Relaxed)
    });
    if !matches!(result, Ok(Some(_))) {
        first.handoff.abandon();
    }
    (result, t.elapsed())
}

/// The hidden state of a split prefill: every token's (NPU part first), or the last one's; `None` if either part
/// stopped.
pub(super) fn join_hidden(
    npu_hidden: Option<Vec<f32>>,
    gpu_hidden: Option<Vec<f32>>,
    all_hidden: bool,
) -> Result<Option<Vec<f32>>, ModelError> {
    let (Some(npu_hidden), Some(gpu_hidden)) = (npu_hidden, gpu_hidden) else {
        return Ok(None);
    };
    Ok(Some(if all_hidden {
        let mut all = npu_hidden;
        all.extend(gpu_hidden);
        all
    } else {
        gpu_hidden
    }))
}
