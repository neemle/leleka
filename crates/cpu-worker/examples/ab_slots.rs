//! Paired A/B of one cache slot against several in one worker process, for a pool of agents sending requests one
//! after the other (CPU prefill only, so the outputs can be compared exactly).
//!
//! Run: `cargo run --release -p leleka-cpu-worker --example ab_slots -- <model.gguf> [agents] [turns] [pairs]
//! [max_new] [threads] [header chars] [tool chars]`
//!
//! `agents` agents share one system and developer prefix (`header chars` of instructions) and each has its own task.
//! They take turns round-robin. A turn's prompt is the previous prompt, then the assistant message re-rendered the
//! way Harmony history is (the generated reasoning is dropped: `<|channel|>final<|message|>Noted.<|end|>`), then a
//! new user message with `tool chars` characters of tool output. So the tokens the worker generated never match the
//! next prompt past their first token, and each agent's cache diverges from its next prompt right after the old
//! prompt, as in a real Harmony agent. Every prompt is tokenized whole, as the control plane does.
//!
//! Arm `1 slot` serves them with the worker's single cache, arm `N slots` with one slot per agent
//! (`GptOssEngine::set_cache_slots`). Each arm starts from a cold cache; arms alternate in order per pair. Prints per
//! request the prompt tokens, the tokens reused from the cache and the prompt time, then per arm the totals, and
//! whether the greedy outputs of the two arms are identical (they must be: reuse is bit-exact).

use leleka_cpu_worker::engine::{self, LoadOptions};
use leleka_cpu_worker::serve::serve;
use leleka_gguf::Gguf;
use leleka_tokenizer::gguf_bpe::GgufBpe;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};

/// The worker's output; once a request is answered it sends `QUIT` on the input channel.
#[derive(Clone)]
struct Shared(Arc<Mutex<Vec<u8>>>, mpsc::Sender<Vec<u8>>);

impl Write for Shared {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        if buf.starts_with(b"DONE ") || buf.starts_with(b"ERR") {
            let _ = self.1.send(b"QUIT\n".to_vec());
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Input lines arriving on a channel; blocks until the next one.
struct Input(mpsc::Receiver<Vec<u8>>, Cursor<Vec<u8>>);

impl Read for Input {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.1.position() as usize >= self.1.get_ref().len() {
            match self.0.recv() {
                Ok(line) => self.1 = Cursor::new(line),
                Err(_) => return Ok(0),
            }
        }
        self.1.read(buf)
    }
}

struct Run {
    tokens: Vec<u32>,
    prompt_ms: f64,
    decode_ms: f64,
    reused: u64,
}

fn run(engine: &mut engine::GptOssEngine, stops: &[u32], prompt: &[u32], max_new: usize) -> Run {
    let ids = prompt.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let (tx, rx) = mpsc::channel();
    tx.send(format!("GEN {max_new} temperature=0 {ids}\n").into_bytes())
        .expect("send");
    let out = Shared(Arc::default(), tx);
    serve(
        engine,
        BufReader::new(Input(rx, Cursor::default())),
        out.clone(),
        stops,
        0,
    )
    .expect("serve");
    let text = String::from_utf8(out.0.lock().unwrap().clone()).expect("utf-8");
    parse_run(&text)
}

/// The generated tokens and the timings of the `DONE` line in the worker's output.
fn parse_run(text: &str) -> Run {
    let mut tokens = Vec::new();
    for line in text.lines() {
        if let Some(t) = line.strip_prefix("T ") {
            tokens.push(t.parse().expect("token id"));
        } else if let Some(done) = line.strip_prefix("DONE ") {
            let f: Vec<&str> = done.split(' ').collect();
            return Run {
                tokens,
                prompt_ms: f[2].parse().expect("prompt ms"),
                decode_ms: f[3].parse().expect("decode ms"),
                reused: f[7].parse().expect("reused"),
            };
        } else if line.starts_with("ERR") {
            panic!("worker error: {line}");
        }
    }
    panic!("no DONE line in {text}");
}

/// Deterministic pseudo-source of about `chars` characters.
fn filler(seed: u64, chars: usize) -> String {
    const WORDS: [&str; 24] = [
        "fn", "let", "mut", "self", "return", "match", "impl", "struct", "Vec", "String", "Result", "Option", "usize",
        "for", "in", "if", "else", "pub", "use", "mod", "const", "loop", "while", "break",
    ];
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut out = String::new();
    let mut line = 0;
    while out.len() < chars {
        out.push_str(&format!("{line}  "));
        for _ in 0..4 + next(6) {
            out.push_str(&format!("{}{} ", WORDS[next(WORDS.len() as u64) as usize], next(99)));
        }
        out.push_str(";\n");
        line += 1;
    }
    out
}

/// What the command line asks for.
struct Settings {
    agents: usize,
    turns: usize,
    pairs: usize,
    max_new: usize,
    threads: usize,
    header_chars: usize,
    tool_chars: usize,
}

fn parse_settings(args: &[String]) -> Settings {
    let arg = |i: usize, default: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
    Settings {
        agents: arg(1, 3),
        turns: arg(2, 3),
        pairs: arg(3, 2),
        max_new: arg(4, 24),
        threads: arg(5, std::thread::available_parallelism().map_or(1, |n| n.get())),
        header_chars: arg(6, 1600),
        tool_chars: arg(7, 2400),
    }
}

/// The system and developer messages every agent starts with.
fn system_header(st: &Settings) -> String {
    format!(
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: \
            2024-06\nCurrent date: 2026-10-17\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. \
            Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\nYou are a \
            coding agent in a Rust repository.\n{}<|end|>",
        filler(7, st.header_chars)
    )
}

/// The prompts of one agent, one per turn, each tokenized whole.
fn agent_prompts(tokenizer: &GgufBpe, header: &str, a: usize, st: &Settings) -> Vec<Vec<u32>> {
    let mut text = format!(
        "{header}<|start|>user<|message|>Task {a}: review module number {} and report what it \
            does.<|end|><|start|>assistant",
        a * 7 + 3
    );
    (0..st.turns)
        .map(|t| {
            if t > 0 {
                text.push_str(&format!(
                    concat!(
                        "<|channel|>final<|message|>Noted.<|end|>",
                        "<|start|>user<|message|>{}<|end|><|start|>assistant"
                    ),
                    filler(100 + (a * 10 + t) as u64, st.tool_chars)
                ));
            }
            tokenizer.encode(&text, true)
        })
        .collect()
}

/// prompts[agent][turn]: each tokenized whole, as the control plane does.
fn build_prompts(tokenizer: &GgufBpe, st: &Settings) -> Vec<Vec<Vec<u32>>> {
    let header = system_header(st);
    (0..st.agents)
        .map(|a| agent_prompts(tokenizer, &header, a, st))
        .collect()
}

/// The outputs of the first run, which every later run must reproduce, and whether they all did.
struct Comparison {
    reference: Vec<Vec<u32>>,
    identical: bool,
}

/// The line of one finished request.
fn print_turn((pair, slots, a, t): (usize, usize, usize, usize), prompt_len: usize, r: &Run, same: bool) {
    println!(
        "pair {pair} {} slot(s) agent {a} turn {t}: {} prompt tokens, {} reused, prompt {:.0} ms, decode \
        {:.0} ms, {} tokens, identical={same}",
        slots,
        prompt_len,
        r.reused,
        r.prompt_ms,
        r.decode_ms,
        r.tokens.len()
    );
}

impl Comparison {
    /// Whether request number `index` reproduced the first run's output (the first run becomes the reference).
    fn check(&mut self, index: usize, tokens: &[u32]) -> bool {
        if self.reference.len() <= index {
            self.reference.push(tokens.to_vec());
        }
        let same = self.reference[index] == tokens;
        self.identical &= same;
        same
    }
}

/// Every agent's every turn in turn order with `slots` cache slots; the prompt seconds.
fn run_scenario(
    engine: &mut engine::GptOssEngine,
    stops: &[u32],
    prompts: &[Vec<Vec<u32>>],
    (pair, slots, max_new): (usize, usize, usize),
    cmp: &mut Comparison,
) -> f64 {
    engine.set_cache_slots(slots);
    engine.reset_cache();
    let (mut prompt_ms, mut computed, mut reused_total) = (0.0, 0u64, 0u64);
    for t in 0..prompts[0].len() {
        for (a, agent_prompts) in prompts.iter().enumerate() {
            let prompt = &agent_prompts[t];
            let r = run(engine, stops, prompt, max_new);
            let index = t * prompts.len() + a;
            prompt_ms += r.prompt_ms;
            reused_total += r.reused;
            computed += prompt.len() as u64 - r.reused;
            let same = cmp.check(index, &r.tokens);
            print_turn((pair, slots, a, t), prompt.len(), &r, same);
        }
    }
    println!(
        "pair {pair} {slots} slot(s): prompt time {:.1} s, {computed} tokens computed, {reused_total} reused",
        prompt_ms / 1000.0
    );
    prompt_ms / 1000.0
}

fn report_totals(agents: usize, totals: &[Vec<f64>; 2], identical: bool) {
    let ratios: Vec<f64> = totals[0].iter().zip(&totals[1]).map(|(a, b)| a / b).collect();
    println!(
        "total prompt time, 1 slot {:?} s, {agents} slots {:?} s; paired speed-up {:?}; outputs of all runs \
        identical: {identical}",
        totals[0].iter().map(|x| x.round()).collect::<Vec<_>>(),
        totals[1].iter().map(|x| x.round()).collect::<Vec<_>>(),
        ratios.iter().map(|r| (r * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
}

/// The prompts of every agent and turn, tokenized with the model's vocabulary, and the line that describes them.
fn prepare_prompts(model: &Path, st: &Settings) -> Vec<Vec<Vec<u32>>> {
    let size = std::fs::metadata(model).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(model).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let tokenizer = GgufBpe::from_gguf(&gguf).expect("tokenizer");
    let prompts = build_prompts(&tokenizer, st);
    let sizes: Vec<Vec<usize>> = prompts.iter().map(|p| p.iter().map(Vec::len).collect()).collect();
    let shared = prompts[0][0]
        .iter()
        .zip(&prompts[st.agents - 1][0])
        .take_while(|(a, b)| a == b)
        .count();
    println!(
        "{} agents x {} turns, prompt tokens per agent and turn {sizes:?}, shared prefix {shared} tokens, \
        max_new {}, {} threads",
        st.agents, st.turns, st.max_new, st.threads
    );
    prompts
}

/// The engine with a context for the longest prompt, and its stop tokens.
fn start_engine(model: &Path, st: &Settings, prompts: &[Vec<Vec<u32>>]) -> (engine::GptOssEngine, Vec<u32>) {
    let longest = prompts.iter().flatten().map(Vec::len).max().unwrap_or(0);
    let loaded = engine::load(&LoadOptions {
        model,
        threads: st.threads,
        context: longest + st.max_new + 64,
        warm: true,
    })
    .expect("load");
    (loaded.engine, loaded.stop_tokens)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "usage: ab_slots <model.gguf> [agents] [turns] [pairs] [max_new] [threads] [header chars] [tool chars]"
        );
        std::process::exit(2);
    }
    let st = parse_settings(&args);
    let model = Path::new(&args[0]);
    let prompts = prepare_prompts(model, &st);
    let (mut engine, stops) = start_engine(model, &st, &prompts);
    run(&mut engine, &stops, &prompts[0][0][..64], 1);
    let mut cmp = Comparison {
        reference: Vec::new(),
        identical: true,
    };
    let mut totals: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for pair in 0..st.pairs {
        let order = if pair % 2 == 0 { [1, st.agents] } else { [st.agents, 1] };
        for slots in order {
            let seconds = run_scenario(&mut engine, &stops, &prompts, (pair, slots, st.max_new), &mut cmp);
            totals[usize::from(slots != 1)].push(seconds);
        }
    }
    report_totals(st.agents, &totals, cmp.identical);
}
