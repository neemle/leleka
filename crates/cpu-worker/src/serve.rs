//! The request loop: reads commands, runs generations on a [`Decoder`], writes protocol lines.

use crate::protocol::{self, Command, Finish, Generate};
use leleka_gptoss::sampling::{Rng, sample};
use leleka_gptoss::speculate::Drafter;
use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Headroom the control plane keeps between the prompt plus output budget and the context.
const CONTEXT_MARGIN: usize = 8;
const _: () = assert!(leleka_gptoss::speculate::MAX_DRAFT <= CONTEXT_MARGIN);

/// Where the decode time of one request went, printed with `LELEKA_SPECULATION_LOG` (diagnostics only).
#[derive(Default)]
struct DecodeTimes {
    sample: Duration,
    write: Duration,
    draft: Duration,
    truncate: Duration,
    /// Passes by number of tokens fed (index 1 is a single step): count and total time.
    passes: [(u32, Duration); leleka_gptoss::speculate::MAX_DRAFT + 2],
}

impl DecodeTimes {
    fn report(&self, total: Duration) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let mut accounted = self.sample + self.write + self.draft + self.truncate;
        let mut passes = String::new();
        for (n, (count, time)) in self.passes.iter().enumerate() {
            if *count > 0 {
                accounted += *time;
                passes.push_str(&format!(
                    " {n}:{count}x{:.1}",
                    ms(*time) / f64::from(*count)
                ));
            }
        }
        format!(
            "decode {:.0} ms = passes{passes} (tokens:count x mean ms) | sample {:.0} | write {:.0} | draft {:.0} | truncate {:.0} | other {:.0}",
            ms(total),
            ms(self.sample),
            ms(self.write),
            ms(self.draft),
            ms(self.truncate),
            ms(total.saturating_sub(accounted)),
        )
    }

    fn pass(&mut self, tokens: usize, started: Instant) {
        let slot = &mut self.passes[tokens];
        slot.0 += 1;
        slot.1 += started.elapsed();
    }
}

/// What the loop needs from an inference engine.
pub trait Decoder {
    fn max_context(&self) -> usize;
    /// Make the engine hold `prompt` (reusing a cached prefix) so that [`Decoder::logits`] are the
    /// logits after its last token. `progress(done, total)` is called as it goes; if it returns `false`
    /// the prefill stops and `Ok(None)` is returned. `Ok(Some(n))` reports `n` reused tokens.
    fn prefill(
        &mut self,
        prompt: &[u32],
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Option<usize>, String>;
    /// Logits after the most recent token fed.
    fn logits(&self) -> &[f32];
    /// Feed one generated token.
    fn advance(&mut self, token: u32) -> Result<(), String>;
    /// Whether [`Decoder::advance_many`] and [`Decoder::truncate`] are available and speculation is switched on.
    fn speculating(&self) -> bool {
        false
    }
    /// Number of tokens the engine currently holds (prompt, generated and any unverified draft).
    fn cached_len(&self) -> usize {
        0
    }
    /// Feed `tokens` as one batch and return the logits after each of them; [`Decoder::logits`] is then the
    /// last set. Only called when [`Decoder::speculating`] is true.
    fn advance_many(&mut self, _tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        Err("batch decoding is not supported".into())
    }
    /// Forget every held token after the first `len`.
    fn truncate(&mut self, _len: usize) {}
}

/// Control state shared between the stdin reader thread and the generation loop.
#[derive(Default)]
pub struct Control {
    /// A generation is running (a `STOP` while idle is stale and must not hit the next request).
    active: AtomicBool,
    stop: AtomicBool,
    quit: AtomicBool,
}

/// Serve requests from `input` until `QUIT` or end of input. Writes `READY` first.
pub fn serve<D, R, W>(
    decoder: &mut D,
    input: R,
    output: W,
    stop_tokens: &[u32],
    base_seed: u64,
) -> io::Result<()>
where
    D: Decoder,
    R: BufRead + Send + 'static,
    W: Write,
{
    let output = Arc::new(Mutex::new(output));
    write_line(&output, &protocol::ready_line(decoder.max_context()))?;
    let control = Arc::new(Control::default());
    let (commands, requests) = mpsc::channel::<Result<Generate, String>>();
    let reader_control = control.clone();
    let reader = std::thread::Builder::new()
        .name("leleka-stdin".into())
        .spawn(move || {
            for line in input.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match protocol::parse_command(&line) {
                    Ok(Command::Stop) => {
                        if reader_control.active.load(Ordering::SeqCst) {
                            reader_control.stop.store(true, Ordering::SeqCst);
                        }
                    }
                    Ok(Command::Quit) => break,
                    Ok(Command::Generate(g)) => {
                        if commands.send(Ok(g)).is_err() {
                            break;
                        }
                    }
                    Err(message) => {
                        if commands.send(Err(message)).is_err() {
                            break;
                        }
                    }
                }
            }
            // QUIT or end of input: finish nothing new, abandon what runs
            reader_control.quit.store(true, Ordering::SeqCst);
            reader_control.stop.store(true, Ordering::SeqCst);
            drop(commands);
        })?;

    let mut counter = 0u64;
    while let Ok(request) = requests.recv() {
        if control.quit.load(Ordering::SeqCst) {
            break;
        }
        match request {
            Err(message) => write_line(&output, &protocol::error_line(&message))?,
            Ok(request) => {
                counter += 1;
                let seed = request
                    .seed
                    .unwrap_or_else(|| base_seed.wrapping_add(counter.wrapping_mul(0x9E37_79B9)));
                control.stop.store(false, Ordering::SeqCst);
                control.active.store(true, Ordering::SeqCst);
                let outcome = generate(decoder, &request, stop_tokens, seed, &control, &output);
                control.active.store(false, Ordering::SeqCst);
                match outcome {
                    Ok(()) => {}
                    Err(GenerationError::Protocol(e)) => return Err(e),
                    Err(GenerationError::Engine(message)) => {
                        write_line(&output, &protocol::error_line(&message))?
                    }
                }
            }
        }
    }
    drop(requests);
    let _ = reader.join();
    Ok(())
}

enum GenerationError {
    /// The output pipe failed: nothing more can be reported.
    Protocol(io::Error),
    /// The request failed; answered with an `ERR` line.
    Engine(String),
}

impl From<io::Error> for GenerationError {
    fn from(e: io::Error) -> Self {
        Self::Protocol(e)
    }
}

fn write_line<W: Write>(output: &Mutex<W>, line: &str) -> io::Result<()> {
    let mut out = output.lock().expect("output lock");
    out.write_all(line.as_bytes())?;
    out.flush()
}

fn generate<D: Decoder, W: Write>(
    decoder: &mut D,
    request: &Generate,
    stop_tokens: &[u32],
    seed: u64,
    control: &Control,
    output: &Mutex<W>,
) -> Result<(), GenerationError> {
    let budget = request
        .prompt
        .len()
        .saturating_add(request.max_new as usize)
        .saturating_add(CONTEXT_MARGIN);
    if budget > decoder.max_context() {
        return Err(GenerationError::Engine(
            "prompt, output budget, and 8-token margin exceed context".into(),
        ));
    }
    let started = Instant::now();
    let mut write_failed: Option<io::Error> = None;
    let reused = decoder
        .prefill(&request.prompt, &mut |done, total| {
            if let Err(e) = write_line(output, &protocol::progress_line(done, total)) {
                write_failed = Some(e);
                return false;
            }
            !control.stop.load(Ordering::SeqCst)
        })
        .map_err(GenerationError::Engine)?;
    if let Some(e) = write_failed {
        return Err(e.into());
    }
    let prompt_ms = started.elapsed().as_secs_f64() * 1000.0;
    let prompt_tokens = request.prompt.len() as u64;
    let Some(reused) = reused else {
        write_line(
            output,
            &protocol::done_line(0, prompt_tokens, prompt_ms, 0.0, Finish::Cancel, 0),
        )?;
        return Ok(());
    };
    write_line(output, &protocol::reused_line(reused))?;

    let decode_started = Instant::now();
    let mut rng = Rng::new(seed);
    let mut generated = 0u64;
    // Exact speculative decoding (see `leleka_gptoss::speculate`): drafts are verified as one batch and each
    // emitted token is still sampled from the real logits, in order, so the output equals plain decoding.
    let mut drafter = decoder.speculating().then(Drafter::default);
    let mut history: Vec<u32> = if drafter.is_some() {
        request.prompt.clone()
    } else {
        Vec::new()
    };
    let mut pending: VecDeque<(u32, Vec<f32>)> = VecDeque::new();
    let mut round_drafted = 0usize;
    let mut round_accepted = 0usize;
    let mut speculative_logits: Option<Vec<f32>> = None;
    let (mut drafted_total, mut accepted_total, mut batches) = (0u64, 0u64, 0u64);
    let mut times = DecodeTimes::default();
    let finish = loop {
        if control.stop.load(Ordering::SeqCst) {
            break Finish::Cancel;
        }
        let lap = Instant::now();
        let token = {
            let logits = speculative_logits
                .as_deref()
                .unwrap_or_else(|| decoder.logits());
            sample(logits, request.temperature, request.top_p, &mut rng)
        };
        times.sample += lap.elapsed();
        let lap = Instant::now();
        write_line(output, &protocol::token_line(token))?;
        times.write += lap.elapsed();
        generated += 1;
        if stop_tokens.contains(&token) {
            break Finish::Stop;
        }
        if generated >= u64::from(request.max_new) {
            break Finish::Length;
        }
        let Some(drafter) = drafter.as_mut() else {
            let pass = Instant::now();
            decoder.advance(token).map_err(GenerationError::Engine)?;
            times.pass(1, pass);
            continue;
        };
        history.push(token);
        if pending.front().is_some_and(|(draft, _)| *draft == token) {
            // the draft was right: its logits are already known and its keys are cached
            let (_, logits) = pending.pop_front().expect("checked above");
            speculative_logits = Some(logits);
            round_accepted += 1;
            accepted_total += 1;
            if pending.is_empty() {
                drafter.record(round_drafted, round_accepted);
            }
            continue;
        }
        if !pending.is_empty() {
            // a wrong draft: drop the cache entries past the last confirmed token
            let lap = Instant::now();
            let keep = decoder.cached_len() - pending.len();
            decoder.truncate(keep);
            times.truncate += lap.elapsed();
            pending.clear();
            drafter.record(round_drafted, round_accepted);
        }
        speculative_logits = None;
        let lap = Instant::now();
        let mut drafts = drafter.draft(&history);
        times.draft += lap.elapsed();
        // a draft past the output budget would never be emitted; this also keeps the batch inside the context,
        // which the budget check leaves only CONTEXT_MARGIN tokens beyond
        drafts.truncate((u64::from(request.max_new) - generated - 1) as usize);
        let pass = Instant::now();
        if drafts.is_empty() {
            decoder.advance(token).map_err(GenerationError::Engine)?;
            drafter.observe(1, pass.elapsed().as_secs_f64());
            times.pass(1, pass);
            continue;
        }
        let mut batch = Vec::with_capacity(drafts.len() + 1);
        batch.push(token);
        batch.extend_from_slice(&drafts);
        let mut logits = decoder
            .advance_many(&batch)
            .map_err(GenerationError::Engine)?
            .into_iter();
        drafter.observe(batch.len(), pass.elapsed().as_secs_f64());
        times.pass(batch.len(), pass);
        speculative_logits = logits.next();
        round_drafted = drafts.len();
        round_accepted = 0;
        drafted_total += drafts.len() as u64;
        batches += 1;
        pending = drafts.into_iter().zip(logits).collect();
    };
    if std::env::var_os("LELEKA_SPECULATION_LOG").is_some() {
        if batches > 0 {
            eprintln!(
                "leleka-cpu-worker: speculation: {generated} tokens, {batches} verified batches, {accepted_total} of {drafted_total} drafted tokens accepted"
            );
        }
        eprintln!(
            "leleka-cpu-worker: {} {}",
            if drafter.is_some() {
                "speculating"
            } else {
                "plain"
            },
            times.report(decode_started.elapsed())
        );
    }
    write_line(
        output,
        &protocol::done_line(
            generated,
            prompt_tokens,
            prompt_ms,
            decode_started.elapsed().as_secs_f64() * 1000.0,
            finish,
            reused as u64,
        ),
    )?;
    Ok(())
}
