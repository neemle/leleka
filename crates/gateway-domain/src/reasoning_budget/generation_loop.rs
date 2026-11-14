//! The generation loop of `Service.run` with a reasoning budget: the engine produces tokens, the loop counts the
//! thinking, and when the budget is spent it closes the thinking with the wrap-up sentence and continues from the
//! longer prompt, or ends with "length" when no room is left to answer. `RunState` carries the loop variables between
//! stages.

use super::{Finish, ReasoningScan, Run, RunRequest, TokenCodec, TokenEngine, Utf8Stream};

/// What one token did to the loop.
enum Step {
    Continue,
    Stop,
    Wrap,
}

/// The variables the generation loop of `Service.run` threads through its stages.
struct RunState<'r> {
    request: &'r RunRequest<'r>,
    budget: Option<u64>,
    scan: ReasoningScan,
    detok: Utf8Stream,
    prompt: Vec<u32>,
    thought: u64,
    n: usize,
    finish: Finish,
    raw_ids: Vec<u32>,
    text: String,
    wrapped_after: Option<u64>,
}

impl<'r> RunState<'r> {
    fn new(request: &'r RunRequest<'r>) -> Self {
        Self {
            request,
            budget: if request.thinking {
                request.budget
            } else {
                None
            },
            scan: ReasoningScan {
                reasoning: request.thinking,
                held: String::new(),
            },
            detok: Utf8Stream::default(),
            prompt: request.prompt.to_vec(),
            thought: 0,
            n: 0,
            finish: Finish::Length,
            raw_ids: Vec::new(),
            text: String::new(),
            wrapped_after: None,
        }
    }

    /// The token's text goes through the decoder and the reasoning scan into the output text.
    fn feed_token<C: TokenCodec>(&mut self, codec: &C, token: u32) {
        let delta = self.detok.push(&codec.token_bytes(token));
        self.scan.feed(&delta);
        self.text.push_str(&delta);
    }

    fn on_token<C: TokenCodec>(&mut self, codec: &C, token: u32, segment: &mut Vec<u32>) -> Step {
        self.n += 1;
        if self.request.stop_ids.contains(&token) {
            self.finish = Finish::Stop;
            self.raw_ids.push(token);
            return Step::Stop;
        }
        self.raw_ids.push(token);
        segment.push(token);
        self.feed_token(codec, token);
        if self.budget.is_some() && self.scan.reasoning {
            self.thought += 1;
            // at a clean point: no tag held back, no character split across tokens
            if self.thought >= self.budget.unwrap_or(u64::MAX)
                && self.scan.held.is_empty()
                && !self.detok.pending()
            {
                return Step::Wrap;
            }
        }
        Step::Continue
    }

    /// One pass of the engine over the prompt: the tokens it produced and whether the budget asks to wrap up.
    fn segment<E: TokenEngine, C: TokenCodec>(
        &mut self,
        engine: &mut E,
        codec: &C,
    ) -> Result<(Vec<u32>, bool), String> {
        let mut segment = Vec::new();
        let max_new = self.request.max_new.saturating_sub(self.n);
        let tokens = engine.generate(&self.prompt, max_new);
        for token in tokens {
            match self.on_token(codec, token?, &mut segment) {
                Step::Continue => {}
                Step::Stop => return Ok((segment, false)),
                Step::Wrap => return Ok((segment, true)),
            }
        }
        Ok((segment, false))
    }

    /// Closes the thinking; false when no room is left to answer ("length", as without a budget).
    fn wrap_up<C: TokenCodec>(&mut self, codec: &C, segment: &[u32]) -> bool {
        self.budget = None;
        let extra = codec.wrap_up_ids();
        if self
            .request
            .max_new
            .saturating_sub(self.n)
            .saturating_sub(extra.len())
            < 1
        {
            return false;
        }
        self.wrapped_after = Some(self.thought);
        for &token in &extra {
            self.n += 1;
            self.raw_ids.push(token);
            self.feed_token(codec, token);
        }
        self.prompt.extend_from_slice(segment);
        self.prompt.extend_from_slice(&extra);
        true
    }

    fn into_run(self) -> Run {
        Run {
            finish: self.finish,
            completion_tokens: self.n,
            generated: self.raw_ids,
            wrapped_after: self.wrapped_after,
            text: self.text,
        }
    }
}

/// The generation loop of `Service.run`. `cancel` is polled where Python reads `cancel.is_set()`.
pub fn run<E: TokenEngine, C: TokenCodec>(
    engine: &mut E,
    codec: &C,
    request: &RunRequest<'_>,
    cancel: impl Fn() -> bool,
) -> Result<Run, String> {
    let mut state = RunState::new(request);
    loop {
        let (segment, wrap) = state.segment(engine, codec)?;
        if !wrap || cancel() {
            break;
        }
        if !state.wrap_up(codec, &segment) {
            break;
        }
    }
    if cancel() {
        state.finish = Finish::Cancel;
    }
    Ok(state.into_run())
}
