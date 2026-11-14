//! The single-token generation step loop.
use super::{
    AtomicBool, BackendError, Clock, DenseWeightCache, Dimension, ErrorCode, EvaluationExecution, FinishReason,
    GENERATION_TIMEOUT, GenerationEvent, GenerationFailure, GenerationSink, Instant, KarPleCache, ModelBinding,
    MoeWeightCache, MtpDecoder, Ordering, OutputStage, Position, QwenForward, QwenSession, Shared, SystemClock,
    TargetStepProduct, TokenId, Tokenizer, Usage, Utf8Pending, emit_event, error, exhausted, generate_mtp, invalid,
    measurement, native_position, unavailable, unsupported,
};
use crate::qwen_forward::executor::{PrefillChunkInputs, StepCaches, StepRequest};

pub(super) struct Generation<'a, 'context, 'driver, C: Clock = SystemClock> {
    pub(super) execution: EvaluationExecution,
    pub(super) measurement: Option<&'a std::cell::RefCell<measurement::Recorder>>,
    pub(super) binding: &'a ModelBinding,
    pub(super) output: &'a OutputStage<'context, 'driver>,
    pub(super) kar_cache: Option<&'a mut KarPleCache<'context>>,
    pub(super) moe_cache: &'a mut MoeWeightCache<'context>,
    pub(super) dense_cache: &'a DenseWeightCache<'context>,
    // The cache and session share the actual actor Context lifetime. Driver
    // ownership remains separate in OutputStage; no reference is extended.
    pub(super) session: &'a mut QwenSession<'context>,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) sink: &'a GenerationSink,
    pub(super) cancel: &'a AtomicBool,
    pub(super) shared: &'a Shared,
    pub(super) context_tokens: u32,
    pub(super) eos: u32,
    pub(super) mtp: bool,
    /// Read once per request or tile, never per kernel; the deadline checks compare against that reading.
    pub(super) clock: C,
}
/// One prefill tile: its prompt tokens, the position of the first one and the token that follows the tile (if known).
#[derive(Clone, Copy)]
pub(super) struct PrefillTile<'t> {
    pub(super) tokens: &'t [u32],
    pub(super) position: usize,
    pub(super) known_next: Option<u32>,
}
impl<C: Clock> Generation<'_, '_, '_, C> {
    pub(super) fn observe(&self, f: impl FnOnce(&mut measurement::Recorder)) {
        if let Some(recorder) = self.measurement {
            f(&mut recorder.borrow_mut());
        }
    }
    pub(super) fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.shared.shutdown.load(Ordering::Acquire) || self.sink.is_closed()
    }
    fn forward_failure(&self, failure: crate::qwen_forward::contract::Error, position: Position) -> BackendError {
        // Fixed enums and numeric position only; no token/prompt/path
        // diagnostics. A stderr failure cannot replace the real error.
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-native phase=forward position={} error={failure:?}",
            position.get()
        );
        // A failed full step never commits its session. Keep the retained
        // owners for explicit unload, but withdraw serving readiness.
        self.shared.ready.store(false, Ordering::Release);
        match failure {
            crate::qwen_forward::contract::Error::InputAllocation => exhausted("native step allocation failed"),
            crate::qwen_forward::contract::Error::Unsupported(_) => unsupported("native forward operator unavailable"),
            crate::qwen_forward::contract::Error::NonFinite => {
                error(ErrorCode::Internal, "native forward produced invalid values")
            }
            _ => unavailable("native forward failed"),
        }
    }
    pub(super) fn step(&mut self, token: u32, position: usize) -> Result<u32, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let vocabulary = Dimension::new(248_320).map_err(|_| invalid("native vocabulary invalid"))?;

        let token = TokenId::new(u64::from(token), vocabulary).map_err(|_| invalid("native token invalid"))?;
        let position = native_position(self.binding.input_constants(), self.context_tokens, position)?;
        let forwarded = QwenForward::step_cached(
            StepRequest { binding: self.binding, token, position },
            self.session,
            self.output,
            StepCaches { kar: self.kar_cache.as_deref_mut(), moe: Some(self.moe_cache), dense: Some(self.dense_cache) },
        );
        let token = forwarded.map_err(|failure| self.forward_failure(failure, position))?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(token.get())
    }
    pub(super) fn mtp_error(&self, failure: crate::qwen_forward::contract::Error) -> GenerationFailure {
        use crate::qwen_forward::contract::Error;
        #[cfg(test)]
        eprintln!("PUBLIC MTP contract failure={failure:?}");
        self.shared.ready.store(false, Ordering::Release);
        let error = match failure {
            Error::InputAllocation => exhausted("MTP allocation failed"),
            Error::Unsupported(_) => unsupported("MTP operator unavailable"),
            Error::NonFinite => error(ErrorCode::Internal, "MTP produced invalid values"),
            _ => unavailable("MTP forward failed"),
        };
        GenerationFailure::Backend(error)
    }
    pub(super) fn target_step(&mut self, token: u32, position: usize) -> Result<TargetStepProduct, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let token = TokenId::new(u64::from(token), Dimension::new(248320).map_err(|e| self.mtp_error(e))?)
            .map_err(|e| self.mtp_error(e))?;
        let position = native_position(self.binding.input_constants(), self.context_tokens, position)?;
        let result = QwenForward::step_for_mtp_cached(
            StepRequest { binding: self.binding, token, position },
            self.session,
            self.output,
            StepCaches { kar: self.kar_cache.as_deref_mut(), moe: Some(self.moe_cache), dense: Some(self.dense_cache) },
        );
        let product = result.map_err(|e| self.mtp_error(e))?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(product)
    }
    pub(super) fn prefill_tile_cap(&self) -> usize {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        // The selected native prompt admits its actual simultaneous index,
        // INT8 KV and FFN owners under the unchanged request host ceiling.
        if self.moe_cache.uses_strata_adaptive_experts() {
            return 64;
        }
        self.execution.prefill_tile_cap()
    }
    /// The checks every prefill tile passes before any token is typed.
    fn check_prefill_tile(&self, tokens: &[u32], started: Instant) -> Result<(), GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        if self.clock.since(started) > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if tokens.is_empty() || tokens.len() > self.prefill_tile_cap() {
            return Err(invalid("invalid prefill tile").into());
        }
        Ok(())
    }
    fn typed_tile(
        &self,
        tokens: &[u32],
        position: usize,
        vocabulary: Dimension,
    ) -> Result<Vec<TokenId>, GenerationFailure> {
        let mut typed = Vec::new();
        typed.try_reserve_exact(tokens.len()).map_err(|_| exhausted("prefill tile allocation failed"))?;
        for (offset, &token) in tokens.iter().enumerate() {
            let actual = position.checked_add(offset).ok_or_else(|| exhausted("MTP context exhausted"))?;
            let _ = native_position(self.binding.input_constants(), self.context_tokens, actual)?;
            typed.push(TokenId::new(u64::from(token), vocabulary).map_err(|e| self.mtp_error(e))?);
        }
        Ok(typed)
    }
    pub(super) fn prefill_chunk(
        &mut self,
        tile: PrefillTile<'_>,
        draft: &mut MtpDecoder,
        started: Instant,
    ) -> Result<Option<TargetStepProduct>, GenerationFailure> {
        let PrefillTile { tokens, position, known_next } = tile;
        self.check_prefill_tile(tokens, started)?;
        let (typed, next) = self.typed_tile_and_next(tokens, position, known_next)?;
        let stopped = stop_check(self.cancel, self.shared, self.sink, &self.clock, started);
        let forward = prefill_forward(self.execution);
        let host_remaining = draft.prefill_host_remaining(512 * 1024 * 1024).map_err(|e| self.mtp_error(e))?;
        let inputs = PrefillChunkInputs {
            binding: self.binding,
            tokens: &typed,
            known_next: next,
            output: self.output,
            kar_cache: self.kar_cache.as_deref_mut(),
            dense_cache: self.dense_cache,
            host_remaining,
        };
        let result = forward(inputs, self.session, draft, self.moe_cache, stopped);
        self.finish_prefill(result, started, stopped)
    }
    fn typed_tile_and_next(
        &self,
        tokens: &[u32],
        position: usize,
        known_next: Option<u32>,
    ) -> Result<(Vec<TokenId>, Option<TokenId>), GenerationFailure> {
        let vocabulary = Dimension::new(248320).map_err(|e| self.mtp_error(e))?;
        let typed = self.typed_tile(tokens, position, vocabulary)?;
        let next = known_next
            .map(|token| TokenId::new(u64::from(token), vocabulary))
            .transpose()
            .map_err(|e| self.mtp_error(e))?;
        Ok((typed, next))
    }
    /// A stop that interrupted the executor is a cancellation or the deadline, not an unsupported operator.
    fn finish_prefill(
        &self,
        result: crate::qwen_forward::contract::Result<Option<TargetStepProduct>>,
        started: Instant,
        stopped: impl Fn() -> bool,
    ) -> Result<Option<TargetStepProduct>, GenerationFailure> {
        let product = match result {
            Err(crate::qwen_forward::contract::Error::Unsupported(crate::qwen_forward::contract::Stage::Executor))
                if stopped() =>
            {
                if self.clock.since(started) > GENERATION_TIMEOUT {
                    return Err(unavailable("generation deadline exceeded").into());
                }
                return Err(GenerationFailure::Cancelled);
            }
            other => other.map_err(|e| self.mtp_error(e))?,
        };
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(product)
    }
    pub(super) fn emit(&self, event: GenerationEvent) -> Result<(), GenerationFailure> {
        emit_event(self.sink, &|| self.cancelled(), &self.clock, event)
    }
}
/// Whether the request was cancelled, the service is shutting down, the client left or the deadline passed.
fn stop_requested<C: Clock>(
    cancel: &AtomicBool,
    shared: &Shared,
    sink: &GenerationSink,
    clock: &C,
    started: Instant,
) -> bool {
    cancel.load(Ordering::Acquire)
        || shared.shutdown.load(Ordering::Acquire)
        || sink.is_closed()
        || clock.since(started) > GENERATION_TIMEOUT
}

/// The stop predicate handed to the executor, which polls it between launches.
fn stop_check<'a, C: Clock>(
    cancel: &'a AtomicBool,
    shared: &'a Shared,
    sink: &'a GenerationSink,
    clock: &'a C,
    started: Instant,
) -> impl Fn() -> bool + Copy + 'a {
    move || stop_requested(cancel, shared, sink, clock, started)
}

type PrefillForward<F> = for<'d> fn(
    PrefillChunkInputs<'_, '_, '_, '_, '_>,
    &mut QwenSession<'d>,
    &mut MtpDecoder,
    &mut MoeWeightCache<'d>,
    F,
) -> crate::qwen_forward::contract::Result<Option<TargetStepProduct>>;

/// The joint prefill-chunk entry point of the selected execution. This is an incremental transaction cap, not an
/// unbounded host pool: verified model and already committed KV/cache owners stay outside it.
fn prefill_forward<F: FnMut() -> bool>(execution: EvaluationExecution) -> PrefillForward<F> {
    match execution {
        EvaluationExecution::Native => QwenForward::prefill_chunk_cached_joint,
        EvaluationExecution::ExperimentalWindowed256RetainedGr => {
            QwenForward::prefill_chunk_windowed256_retained_gr_joint
        }
        EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr => {
            QwenForward::prefill_chunk_native_integer_iq3_windowed256_retained_gr_joint
        }
        EvaluationExecution::ExperimentalResidentMmq
        | EvaluationExecution::ExperimentalNativeResidentMmq
        | EvaluationExecution::ExperimentalNativeIntegerIq3Mmq => QwenForward::prefill_chunk_mmq_joint,
    }
}

/// The per-token prompt loop of the single-token path; returns the token predicted after the prompt.
fn read_prompt_tokens<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    prompt: &[u32],
    start: Instant,
) -> Result<u32, GenerationFailure> {
    let mut next = 0;
    for (position, &token) in prompt.iter().enumerate() {
        if run.clock.since(start) > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        next = run.step(token, position)?;
    }
    Ok(next)
}

/// The decode loop's state: the pending UTF-8 bytes, the emitted token count and the token to emit next.
struct Decoding {
    utf8: Utf8Pending,
    count: u64,
    next: u32,
}

/// The end-of-sequence token: flush the pending bytes and publish the usage.
fn finish_at_eos<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    state: &mut Decoding,
    prompt_len: usize,
) -> Result<Usage, GenerationFailure> {
    state.utf8.finish()?;
    let usage = Usage { input_tokens: prompt_len as u64, output_tokens: state.count + 1, reused_input_tokens: 0 };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    run.observe(|r| r.decoded());
    Ok(usage)
}

/// One decode iteration; `Some(usage)` when the end-of-sequence token finished the request.
fn decode_one<C: Clock>(
    run: &mut Generation<'_, '_, '_, C>,
    state: &mut Decoding,
    (prompt_len, index, max): (usize, u32, u32),
    start: Instant,
) -> Result<Option<Usage>, GenerationFailure> {
    if run.clock.since(start) > GENERATION_TIMEOUT {
        return Err(unavailable("generation deadline exceeded").into());
    }
    if run.cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    let next = state.next;
    run.observe(|r| r.token(next));
    if next == run.eos {
        return finish_at_eos(run, state, prompt_len).map(Some);
    }
    let bytes = run.tokenizer.decode_bytes(&[next]).map_err(|_| unavailable("native token decoding failed"))?;
    if let Some(text) = state.utf8.push(&bytes)? {
        run.emit(GenerationEvent::TextDelta { text })?;
    }
    state.count += 1;
    if index + 1 < max {
        state.next = run.step(next, prompt_len + index as usize)?;
    }
    Ok(None)
}

pub(super) fn generate<C: Clock>(
    mut run: Generation<'_, '_, '_, C>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    if run.mtp {
        return generate_mtp(run, prompt, max);
    }
    let start = run.clock.now();
    let next = read_prompt_tokens(&mut run, prompt, start)?;
    run.observe(|r| r.prefilled());
    let mut state = Decoding { utf8: Utf8Pending::default(), count: 0, next };
    for index in 0..max {
        if let Some(usage) = decode_one(&mut run, &mut state, (prompt.len(), index, max), start)? {
            return Ok((FinishReason::Stop, usage));
        }
    }
    state.utf8.finish_length(|text| run.emit(GenerationEvent::TextDelta { text }))?;
    let usage = Usage { input_tokens: prompt.len() as u64, output_tokens: state.count, reused_input_tokens: 0 };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    run.observe(|r| r.decoded());
    Ok((FinishReason::Length, usage))
}
