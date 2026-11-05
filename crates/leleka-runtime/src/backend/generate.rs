//! The single-token generation step loop.
use super::*;

pub(super) struct Generation<'a, 'context, 'driver> {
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
}
pub(super) enum GenerationFailure {
    Cancelled,
    Backend(BackendError),
}
impl From<BackendError> for GenerationFailure {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}
impl Generation<'_, '_, '_> {
    pub(super) fn observe(&self, f: impl FnOnce(&mut measurement::Recorder)) {
        if let Some(recorder) = self.measurement {
            f(&mut recorder.borrow_mut());
        }
    }
    pub(super) fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
            || self.shared.shutdown.load(Ordering::Acquire)
            || self.sink.is_closed()
    }
    pub(super) fn step(&mut self, token: u32, position: usize) -> Result<u32, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let vocabulary =
            Dimension::new(248_320).map_err(|_| invalid("native vocabulary invalid"))?;

        let token = TokenId::new(u64::from(token), vocabulary)
            .map_err(|_| invalid("native token invalid"))?;
        let position = native_position(
            self.binding.input_constants(),
            self.context_tokens,
            position,
        )?;
        let forwarded = QwenForward::step_cached(
            self.binding,
            token,
            position,
            self.session,
            self.output,
            self.kar_cache.as_deref_mut(),
            self.moe_cache,
            self.dense_cache,
        );
        let token = forwarded.map_err(|failure| {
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
                crate::qwen_forward::contract::Error::InputAllocation => {
                    exhausted("native step allocation failed")
                }
                crate::qwen_forward::contract::Error::Unsupported(_) => {
                    unsupported("native forward operator unavailable")
                }
                crate::qwen_forward::contract::Error::NonFinite => error(
                    ErrorCode::Internal,
                    "native forward produced invalid values",
                ),
                _ => unavailable("native forward failed"),
            }
        })?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(token.get())
    }
    pub(super) fn mtp_error(
        &self,
        failure: crate::qwen_forward::contract::Error,
    ) -> GenerationFailure {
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
    pub(super) fn target_step(
        &mut self,
        token: u32,
        position: usize,
    ) -> Result<TargetStepProduct, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let token = TokenId::new(
            u64::from(token),
            Dimension::new(248320).map_err(|e| self.mtp_error(e))?,
        )
        .map_err(|e| self.mtp_error(e))?;
        let position = native_position(
            self.binding.input_constants(),
            self.context_tokens,
            position,
        )?;
        let result = QwenForward::step_for_mtp_cached(
            self.binding,
            token,
            position,
            self.session,
            self.output,
            self.kar_cache.as_deref_mut(),
            Some(self.moe_cache),
            Some(self.dense_cache),
        );
        let product = result.map_err(|e| self.mtp_error(e))?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(product)
    }
    pub(super) fn prefill_tile_cap(&self) -> usize {
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        // The selected native prompt admits its actual simultaneous index,
        // INT8 KV and FFN owners under the unchanged request host ceiling.
        if self.moe_cache.uses_strata_adaptive_experts() {
            return 64;
        }
        self.execution.prefill_tile_cap()
    }
    pub(super) fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        position: usize,
        known_next: Option<u32>,
        draft: &mut MtpDecoder,
        started: Instant,
    ) -> Result<Option<TargetStepProduct>, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        if started.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if tokens.is_empty() || tokens.len() > self.prefill_tile_cap() {
            return Err(invalid("invalid prefill tile").into());
        }
        let vocabulary = Dimension::new(248320).map_err(|e| self.mtp_error(e))?;
        let mut typed = Vec::new();
        typed
            .try_reserve_exact(tokens.len())
            .map_err(|_| exhausted("prefill tile allocation failed"))?;
        for (offset, &token) in tokens.iter().enumerate() {
            let actual = position
                .checked_add(offset)
                .ok_or_else(|| exhausted("MTP context exhausted"))?;
            let _ = native_position(self.binding.input_constants(), self.context_tokens, actual)?;
            typed.push(TokenId::new(u64::from(token), vocabulary).map_err(|e| self.mtp_error(e))?);
        }
        let next = known_next
            .map(|token| TokenId::new(u64::from(token), vocabulary))
            .transpose()
            .map_err(|e| self.mtp_error(e))?;
        let cancel = self.cancel;
        let shared = self.shared;
        let sink = self.sink;
        let stopped = || {
            cancel.load(Ordering::Acquire)
                || shared.shutdown.load(Ordering::Acquire)
                || sink.is_closed()
                || started.elapsed() > GENERATION_TIMEOUT
        };
        // This is an incremental transaction cap, not an unbounded host pool.
        // Verified model and already committed KV/cache owners stay outside it.
        let forward = match self.execution {
            EvaluationExecution::Native => QwenForward::prefill_chunk_cached_joint,
            EvaluationExecution::ExperimentalWindowed256RetainedGr => {
                QwenForward::prefill_chunk_windowed256_retained_gr_joint
            }
            EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr => {
                QwenForward::prefill_chunk_native_integer_iq3_windowed256_retained_gr_joint
            }
            EvaluationExecution::ExperimentalResidentMmq
            | EvaluationExecution::ExperimentalNativeResidentMmq
            | EvaluationExecution::ExperimentalNativeIntegerIq3Mmq => {
                QwenForward::prefill_chunk_mmq_joint
            }
        };
        let host_remaining = draft
            .prefill_host_remaining(512 * 1024 * 1024)
            .map_err(|e| self.mtp_error(e))?;
        let result = forward(
            self.binding,
            &typed,
            next,
            self.session,
            draft,
            self.output,
            self.kar_cache.as_deref_mut(),
            self.moe_cache,
            self.dense_cache,
            host_remaining,
            stopped,
        );
        let product = match result {
            Err(crate::qwen_forward::contract::Error::Unsupported(
                crate::qwen_forward::contract::Stage::Executor,
            )) if stopped() => {
                if started.elapsed() > GENERATION_TIMEOUT {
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
        let start = Instant::now();
        loop {
            if self.cancelled() {
                return Err(GenerationFailure::Cancelled);
            }
            match self.sink.try_emit(event.clone()) {
                Ok(()) => return Ok(()),
                Err(ContractError::GenerationBackpressure)
                    if start.elapsed() < BACKPRESSURE_TIMEOUT =>
                {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(ContractError::GenerationClosed) => return Err(GenerationFailure::Cancelled),
                _ => {
                    return Err(
                        exhausted("generation output backpressure deadline exceeded").into(),
                    );
                }
            }
        }
    }
}
pub(super) fn generate(
    mut run: Generation<'_, '_, '_>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    if run.mtp {
        return generate_mtp(run, prompt, max);
    }
    let start = Instant::now();
    let mut next = 0;
    for (position, &token) in prompt.iter().enumerate() {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        next = run.step(token, position)?;
    }
    run.observe(|r| r.prefilled());
    let mut utf8 = Utf8Pending::default();
    let mut count = 0;
    for index in 0..max {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if run.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        run.observe(|r| r.token(next));
        if next == run.eos {
            utf8.finish()?;
            let usage = Usage {
                input_tokens: prompt.len() as u64,
                output_tokens: count + 1,
                reused_input_tokens: 0,
            };
            run.emit(GenerationEvent::Usage(usage.clone()))?;
            run.observe(|r| r.decoded());
            return Ok((FinishReason::Stop, usage));
        }
        let bytes = run
            .tokenizer
            .decode_bytes(&[next])
            .map_err(|_| unavailable("native token decoding failed"))?;
        if let Some(text) = utf8.push(&bytes)? {
            run.emit(GenerationEvent::TextDelta { text })?;
        }
        count += 1;
        if index + 1 < max {
            next = run.step(next, prompt.len() + index as usize)?;
        }
    }
    utf8.finish_length(|text| run.emit(GenerationEvent::TextDelta { text }))?;
    let usage = Usage {
        input_tokens: prompt.len() as u64,
        output_tokens: count,
        reused_input_tokens: 0,
    };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    run.observe(|r| r.decoded());
    Ok((FinishReason::Length, usage))
}
