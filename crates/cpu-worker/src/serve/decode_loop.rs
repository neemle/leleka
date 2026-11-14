//! The token loop of one generation: sampling, output, and exact speculative decoding.

use super::{
    Control, DecodeTimes, Decoder, Drafter, Finish, Generate, GenerationError, Instant, Mutex, Ordering, Rng, VecDeque,
    Write, protocol, sample, write_line,
};

/// Exact speculative decoding (see `leleka_gptoss::speculate`): drafts are verified as one batch and each emitted
/// token is still sampled from the real logits, in order, so the output equals plain decoding.
struct Speculation {
    drafter: Drafter,
    history: Vec<u32>,
    /// Drafted tokens awaiting confirmation with the logits their batch produced.
    pending: VecDeque<(u32, Vec<f32>)>,
    round_drafted: usize,
    round_accepted: usize,
    /// The logits of an accepted draft, in place of the decoder's.
    logits: Option<Vec<f32>>,
    drafted_total: u64,
    accepted_total: u64,
    batches: u64,
}

impl Speculation {
    fn new(prompt: &[u32]) -> Self {
        Self {
            drafter: Drafter::default(),
            history: prompt.to_vec(),
            pending: VecDeque::new(),
            round_drafted: 0,
            round_accepted: 0,
            logits: None,
            drafted_total: 0,
            accepted_total: 0,
            batches: 0,
        }
    }

    /// Account for the emitted `token`: confirm a draft, or feed it (with a new draft) to the decoder.
    /// `remaining` is how many more tokens may be emitted after this one.
    fn step<D: Decoder>(
        &mut self,
        decoder: &mut D,
        token: u32,
        remaining: usize,
        times: &mut DecodeTimes,
    ) -> Result<(), GenerationError> {
        self.history.push(token);
        if self.pending.front().is_some_and(|(draft, _)| *draft == token) {
            self.confirm_draft();
            return Ok(());
        }
        if !self.pending.is_empty() {
            self.abandon_pending(decoder, times);
        }
        self.logits = None;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let lap = Instant::now();
        let mut drafts = self.drafter.draft(&self.history);
        times.draft += lap.elapsed();
        // a draft past the output budget would never be emitted; this also keeps the batch inside the context,
        // which the budget check leaves only CONTEXT_MARGIN tokens beyond
        drafts.truncate(remaining);
        self.verify(decoder, token, drafts, times)
    }

    /// The draft was right: its logits are already known and its keys are cached.
    fn confirm_draft(&mut self) {
        let (_, logits) = self.pending.pop_front().expect("checked above");
        self.logits = Some(logits);
        self.round_accepted += 1;
        self.accepted_total += 1;
        if self.pending.is_empty() {
            self.drafter.record(self.round_drafted, self.round_accepted);
        }
    }

    /// A wrong draft: drop the cache entries past the last confirmed token.
    fn abandon_pending<D: Decoder>(&mut self, decoder: &mut D, times: &mut DecodeTimes) {
        let lap = Instant::now();
        let keep = decoder.cached_len() - self.pending.len();
        decoder.truncate(keep);
        times.truncate += lap.elapsed();
        self.pending.clear();
        self.drafter.record(self.round_drafted, self.round_accepted);
    }

    /// One decoder pass: the token alone, or the token followed by its drafts as one batch.
    fn verify<D: Decoder>(
        &mut self,
        decoder: &mut D,
        token: u32,
        drafts: Vec<u32>,
        times: &mut DecodeTimes,
    ) -> Result<(), GenerationError> {
        let pass = Instant::now();
        if drafts.is_empty() {
            decoder.advance(token).map_err(GenerationError::Engine)?;
            self.drafter.observe(1, pass.elapsed().as_secs_f64());
            times.pass(1, pass);
            return Ok(());
        }
        let mut batch = Vec::with_capacity(drafts.len() + 1);
        batch.push(token);
        batch.extend_from_slice(&drafts);
        let mut logits = decoder
            .advance_many(&batch)
            .map_err(GenerationError::Engine)?
            .into_iter();
        self.drafter.observe(batch.len(), pass.elapsed().as_secs_f64());
        times.pass(batch.len(), pass);
        self.logits = logits.next();
        (self.round_drafted, self.round_accepted) = (drafts.len(), 0);
        self.drafted_total += drafts.len() as u64;
        self.batches += 1;
        self.pending = drafts.into_iter().zip(logits).collect();
        Ok(())
    }
}

/// The state of one generation's token loop.
pub(super) struct Decoding {
    rng: Rng,
    pub(super) generated: u64,
    speculation: Option<Speculation>,
    times: DecodeTimes,
}

impl Decoding {
    pub(super) fn new<D: Decoder>(decoder: &D, request: &Generate, seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            generated: 0,
            speculation: decoder.speculating().then(|| Speculation::new(&request.prompt)),
            times: DecodeTimes::default(),
        }
    }

    /// Sample, emit and feed tokens until a stop token, the length budget or a cancel.
    pub(super) fn run<D: Decoder, W: Write>(
        &mut self,
        decoder: &mut D,
        request: &Generate,
        stop_tokens: &[u32],
        (control, output): (&Control, &Mutex<W>),
    ) -> Result<Finish, GenerationError> {
        loop {
            if control.stop.load(Ordering::SeqCst) {
                return Ok(Finish::Cancel);
            }
            let token = self.sample_next(decoder, request);
            self.emit(token, output)?;
            if stop_tokens.contains(&token) {
                return Ok(Finish::Stop);
            }
            if self.generated >= u64::from(request.max_new) {
                return Ok(Finish::Length);
            }
            self.feed(decoder, request, token)?;
        }
    }

    fn sample_next<D: Decoder>(&mut self, decoder: &D, request: &Generate) -> u32 {
        let lap = Instant::now();
        let logits = self
            .speculation
            .as_ref()
            .and_then(|s| s.logits.as_deref())
            .unwrap_or_else(|| decoder.logits());
        let token = sample(logits, request.temperature, request.top_p, &mut self.rng);
        self.times.sample += lap.elapsed();
        token
    }

    fn emit<W: Write>(&mut self, token: u32, output: &Mutex<W>) -> Result<(), GenerationError> {
        let lap = Instant::now();
        write_line(output, &protocol::token_line(token))?;
        self.times.write += lap.elapsed();
        self.generated += 1;
        Ok(())
    }

    /// Hand the emitted token to the decoder: one step, or through the speculation.
    fn feed<D: Decoder>(&mut self, decoder: &mut D, request: &Generate, token: u32) -> Result<(), GenerationError> {
        let Some(speculation) = self.speculation.as_mut() else {
            let pass = Instant::now();
            decoder.advance(token).map_err(GenerationError::Engine)?;
            self.times.pass(1, pass);
            return Ok(());
        };
        let remaining = (u64::from(request.max_new) - self.generated - 1) as usize;
        speculation.step(decoder, token, remaining, &mut self.times)
    }

    /// The diagnostics line of `LELEKA_SPECULATION_LOG`, when set.
    pub(super) fn log(&self, decode_started: Instant) {
        if !crate::settings::speculation_log_enabled() {
            return;
        }
        if let Some(s) = self.speculation.as_ref().filter(|s| s.batches > 0) {
            eprintln!(
                concat!(
                    "leleka-cpu-worker: speculation: {} tokens, {} verified batches, ",
                    "{} of {} drafted tokens accepted"
                ),
                self.generated, s.batches, s.accepted_total, s.drafted_total
            );
        }
        let mode = if self.speculation.is_some() {
            "speculating"
        } else {
            "plain"
        };
        eprintln!(
            "leleka-cpu-worker: {mode} {}",
            self.times.report(decode_started.elapsed())
        );
    }
}
