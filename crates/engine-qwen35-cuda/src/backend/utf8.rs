//! Incremental UTF-8 publication of generated tokens and the terminal event.
use super::*;

#[derive(Default)]
pub(super) struct Utf8Pending(pub(super) Vec<u8>);
impl Utf8Pending {
    pub(super) fn push(&mut self, bytes: &[u8]) -> Result<Option<String>, BackendError> {
        if self
            .0
            .len()
            .checked_add(bytes.len())
            .is_none_or(|len| len > FRAME_LIMIT)
        {
            return Err(exhausted("decoded token exceeds output frame limit"));
        }
        self.0
            .try_reserve(bytes.len())
            .map_err(|_| exhausted("token decoding allocation failed"))?;
        self.0.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.0) {
            Ok(_) => self.0.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(unavailable("native token contains invalid UTF8")),
        };
        if valid == 0 {
            return Ok(None);
        }
        let text = std::str::from_utf8(&self.0[..valid])
            .map_err(|_| unavailable("native UTF8 prefix invalid"))?
            .to_owned();
        self.0.drain(..valid);
        Ok(Some(text))
    }
    /// Length may cut a valid code point between tokens. Match the existing
    /// tokenizer/daemon terminal replacement without advancing model state.
    pub(super) fn finish_length(
        &mut self,
        emit: impl FnOnce(String) -> Result<(), GenerationFailure>,
    ) -> Result<(), GenerationFailure> {
        if self.0.is_empty() {
            return Ok(());
        }
        match std::str::from_utf8(&self.0) {
            Err(error) if error.error_len().is_none() && error.valid_up_to() == 0 => {}
            _ => return Err(unavailable("native token contains invalid UTF8").into()),
        }
        emit("\u{fffd}".to_owned())?;
        self.0.clear();
        Ok(())
    }
    pub(super) fn finish(&self) -> Result<(), BackendError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(unavailable("generation ended with incomplete UTF8"))
        }
    }
}
pub(super) fn emit_terminal(
    sink: &GenerationSink,
    terminal: GenerationTerminal,
    clock: &impl Clock,
) -> Result<(), ContractError> {
    let start = clock.now();
    loop {
        match sink.try_emit(GenerationEvent::Terminal(terminal.clone())) {
            Err(ContractError::GenerationBackpressure)
                if clock.since(start) < BACKPRESSURE_TIMEOUT =>
            {
                thread::sleep(Duration::from_millis(5))
            }
            result => return result,
        }
    }
}

/// Publish one event: wait for room in the stream for at most the backpressure limit, give up at once when `cancelled`
/// says so or the reader is gone.
pub(super) fn emit_event(
    sink: &GenerationSink,
    cancelled: &dyn Fn() -> bool,
    clock: &impl Clock,
    event: GenerationEvent,
) -> Result<(), GenerationFailure> {
    let start = clock.now();
    loop {
        if cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        match sink.try_emit(event.clone()) {
            Ok(()) => return Ok(()),
            Err(ContractError::GenerationBackpressure)
                if clock.since(start) < BACKPRESSURE_TIMEOUT =>
            {
                thread::sleep(Duration::from_millis(5))
            }
            Err(ContractError::GenerationClosed) => return Err(GenerationFailure::Cancelled),
            _ => return Err(exhausted("generation output backpressure deadline exceeded").into()),
        }
    }
}
