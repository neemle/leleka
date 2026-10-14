//! The request loop: reads commands, runs generations on a [`Decoder`], writes protocol lines.

use crate::protocol::{self, Command, Finish, Generate};
use leleka_gptoss::sampling::{Rng, sample};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Headroom the control plane keeps between the prompt plus output budget and the context.
const CONTEXT_MARGIN: usize = 8;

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
    let finish = loop {
        if control.stop.load(Ordering::SeqCst) {
            break Finish::Cancel;
        }
        let token = sample(
            decoder.logits(),
            request.temperature,
            request.top_p,
            &mut rng,
        );
        write_line(output, &protocol::token_line(token))?;
        generated += 1;
        if stop_tokens.contains(&token) {
            break Finish::Stop;
        }
        if generated >= u64::from(request.max_new) {
            break Finish::Length;
        }
        decoder.advance(token).map_err(GenerationError::Engine)?;
    };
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
