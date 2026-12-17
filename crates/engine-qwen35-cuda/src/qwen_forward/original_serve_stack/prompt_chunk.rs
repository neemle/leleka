//! PromptChunk::run (one prefill forward over a chunk, then publication), the conversation cache's device side
//! (`ResumeDevice`) over the stack owners, and the bring-up notes (VRAM ledger, kernel selection, logs).

use super::{
    ChunkCaches, ChunkDraft, Context, DBG_T0, Error, OriginalPrefillArena, OriginalServeStack, PrefixServe,
    PromptChunk, PromptChunkSource, PromptChunkTarget, PromptWeights, RequestOwners, Result, ResumeDevice,
    ServeFailure, ServeRequest, SpecError, StackBlock, StackPoint, StackState, prefix, profile,
};

impl<'ctx> PromptChunk<'_, 'ctx> {
    pub(super) fn run(
        &mut self,
        count: usize,
        arena: &mut OriginalPrefillArena<'_, 'ctx>,
        cancel: &mut impl FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let target = PromptChunkTarget {
            weights: PromptWeights::new(self.binding, self.dense),
            session: &mut *self.session,
            tokens: PromptChunkSource { source: self.source, count },
        };
        let caches = ChunkCaches { kar: self.kar.as_deref_mut(), moe: &mut *self.moe, arena: &mut *arena };
        let draft = ChunkDraft { session: &mut *self.draft, embedding: self.embedding, policy: self.scalar_policy };
        let pending = self.executor.forward(target, caches, draft, &mut *cancel);
        let pending = forward_outcome(pending, cancel)?;
        crate::bringup_trace!("DBG[{:.0}s] forward ok, publishing", dbg_el());
        let _span = super::super::prefill_profile::span(super::super::prefill_profile::Stage::Publish, None);
        pending.publish()?;
        crate::bringup_trace!("DBG[{:.0}s] published", dbg_el());
        Ok(())
    }
}
/// The forward's result: a failure after a cancel request is the cancel, any other is the forward's own error.
fn forward_outcome<P>(pending: Result<P>, cancel: &mut impl FnMut() -> bool) -> std::result::Result<P, SpecError> {
    if let Err(e) = &pending {
        crate::bringup_trace!("DBG[{:.0}s] executor.forward err {e:?}", dbg_el());
    }
    match pending {
        Ok(pending) => Ok(pending),
        Err(error) if cancel() => {
            // the cancel owns the outcome, but a CUDA failure under it must still be seen (STRA-507): the class is
            // all that is left at this point, the driver's own line was printed where the driver error was mapped
            operator_note(&format!("forward under cancel: {error:?}"));
            Err(SpecError::Cancelled)
        }
        Err(error) => Err(SpecError::Forward(error)),
    }
}
/// Bring-up tracing clock (seconds since the first call); remove together with the DBG lines.
/// `LELEKA_SERVE_PROFILE=1`: the card's free VRAM at a point of the stack's life (where the auto-sized cache's room
/// goes).
pub(super) fn vram_note(context: &Context<'_>, label: &str) {
    // LELEKA_VRAM_LEDGER=1: the device allocations that appeared since the previous note, per call site (nothing when
    // off)
    context.report_vram_ledger(label);
    if profile::enabled()
        && let Ok((free, total)) = context.memory_info()
    {
        // the low-water mark of the card's free VRAM over every note of this process: the number the reserve must
        // cover
        static LOWEST_FREE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let lowest = LOWEST_FREE.fetch_min(free, std::sync::atomic::Ordering::Relaxed).min(free);
        eprintln!(
            "DBG vram {label}: free {} MiB of {} MiB (lowest note so far {} MiB)",
            free >> 20,
            total >> 20,
            lowest >> 20
        );
    }
}
pub(crate) fn dbg_el() -> f32 {
    DBG_T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f32()
}

/// One operator line per CPU kind and per CUDA device: which kernel family the process runs on each (logging only).
pub(super) fn report_kernel_selection() {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    for line in leleka_native_cpu_expert::cpu_kernel_report() {
        operator_note(&line);
    }
    for line in leleka_cuda_driver::gpu_kernel_report() {
        operator_note(&line);
    }
}

pub(super) fn operator_note(text: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {text}");
}

pub(super) fn operator_line(what: &str, failure: &ServeFailure) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {what}: {}", failure.describe());
}

pub(super) fn operator_text(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {line}");
}

/// The conversation cache's device side over the stack's own owners.
impl<'a, 'ctx> ResumeDevice for OriginalServeStack<'a, 'ctx> {
    type Point = StackPoint<'ctx>;
    fn zero(&mut self) -> Result<()> {
        if RequestOwners::is_fresh(self) {
            return Ok(());
        }
        RequestOwners::reset(self)
    }
    fn position(&self) -> Result<u64> {
        Ok(self.session.target_origin()?.next_position())
    }
    fn save(&mut self) -> Result<StackPoint<'ctx>> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let session = self.executor.checkpoint_session(self.binding, &mut self.session)?;
        let draft = self.draft.checkpoint(self.binding, &self.session)?;
        Ok(StackPoint { session, draft })
    }
    fn point_position(point: &StackPoint<'ctx>) -> u64 {
        point.session.next_position()
    }
    fn restore(&mut self, point: &StackPoint<'ctx>) -> Result<()> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        // a refused re-stamp touches nothing; a failed physical restore poisons the executor
        let rebased = point.session.rebased_onto_current(&self.session)?;
        let restored = self.executor.restore_session(self.binding, &self.dense, &mut self.session, &rebased);
        if let Err(error) = restored {
            self.mark_broken(error);
        }
        restored
    }
    fn restore_draft(&mut self, point: &StackPoint<'ctx>, resume: usize) -> Result<()> {
        if let Some(error) = self.state.broken {
            return Err(error);
        }
        let result = (|| {
            self.draft.resume_at(self.binding, &self.dense, &self.session, &point.draft)?;
            let upto = i64::try_from(resume).map_err(|_| Error::Overflow)?;
            self.executor.mtp_kv_restore(self.binding, &self.session, &mut self.draft, upto)
        })();
        if let Err(error) = result {
            self.mark_broken(error);
        }
        result
    }
    fn live_in_step(&self) -> bool {
        self.state.broken.is_none()
            && self.session.original_state_lag().is_none()
            && self.draft.in_step(self.binding, &self.session)
    }
    fn available_memory(&self) -> Option<u64> {
        crate::conversation::memory::available_memory(&self.config.memory)
    }
}

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `RequestOwners::resume` with the prefix cache: install the deepest checkpoint that is a prefix of the prompt.
    pub(super) fn prefix_resume(&mut self, request: &ServeRequest) -> Option<usize> {
        let mut prefix = self.prefix.take()?;
        let _resume_span = profile::span("request.resume");
        let resume = if self.state.broken.is_some() {
            prefix.invalidate();
            None
        } else {
            self.prefix_begin(&mut prefix, request)
        };
        self.prefix = Some(prefix);
        resume
    }
    fn prefix_begin(
        &mut self,
        prefix: &mut PrefixServe<StackState, StackBlock>,
        request: &ServeRequest,
    ) -> Option<usize> {
        let n = request.prompt.len();
        match prefix.begin(self, &request.prompt) {
            Ok(Some(start)) => {
                self.state.reused = start.resume;
                self.state.resume_point = start.resume;
                operator_text(&prefix_hit_text(n, &start, prefix));
                Some(start.resume)
            }
            Ok(None) => {
                operator_text(&format!("prefix request: n={n} hit=no resume=0 match_us={:.0}", prefix.last_match_us()));
                None
            }
            Err(error) => {
                // the cache is an optimisation: drop it and start from the empty prompt (`reset`)
                operator_text(&format!("prefix cache: {error:?}; reading the whole prompt"));
                prefix.invalidate();
                None
            }
        }
    }
}

fn prefix_hit_text(n: usize, start: &prefix::Start, prefix: &PrefixServe<StackState, StackBlock>) -> String {
    format!(
        "prefix request: n={n} hit=yes resume={} switched={} branch={} copied_tokens={} import_ms={:.1} \
         (state+kv {:.1}, draft {:.1}) match_us={:.0} live_tokens={}",
        start.resume,
        start.switched,
        start.branch,
        start.copied_tokens,
        start.import_ms,
        prefix.last_import_split().0,
        prefix.last_import_split().1,
        start.match_us,
        prefix.live_tokens()
    )
}
