//! Reference vs fast path vs segment cache on a real prompt text.
//!
//! `cargo run --release -p leleka-tokenizer --example bench_fast -- TOKENIZER_DIR TEXT_FILE [REPEAT]`

use std::{env, fs, path::Path, process::ExitCode, time::Instant};

use leleka_tokenizer::Tokenizer;

fn best<T>(repeat: usize, mut work: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::MAX;
    let mut last = None;
    for _ in 0..repeat {
        let started = Instant::now();
        let value = work();
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
        last = Some(value);
    }
    (best, last.unwrap())
}

/// The next turn: the same history plus a new tail.
fn next_turn(text: &str) -> String {
    let tail = concat!(
        "<|im_start|>user\n<tool_response>\nsome new tool output that has not been seen before\n",
        "</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    format!("{text}{tail}")
}

/// The report: sizes, then one line per mode.
fn report(text: &str, reference: &[u32], ms: [f64; 7]) {
    let [reference_ms, fast_ms, first_ms, warm_ms, next_ms, decode_ms, matches_ms] = ms;
    let mtok = |ms: f64| reference.len() as f64 / ms / 1e3;
    println!("{} bytes, {} tokens", text.len(), reference.len());
    println!("  reference (regex + string BPE) {reference_ms:8.2} ms  {:6.2} Mtok/s", mtok(reference_ms));
    println!("  fast path, no cache            {fast_ms:8.2} ms  {:6.2} Mtok/s", mtok(fast_ms));
    println!("  fast path, cache cold          {first_ms:8.2} ms");
    println!("  cache warm (same text)         {warm_ms:8.2} ms");
    println!("  cache warm + new tail          {next_ms:8.2} ms");
    println!("  decode_bytes                   {decode_ms:8.2} ms");
    println!("  decodes_to                     {matches_ms:8.2} ms");
}

fn load(dir: &str) -> Tokenizer {
    let started = Instant::now();
    let tokenizer = Tokenizer::from_assets(Path::new(dir)).expect("tokenizer assets");
    eprintln!(
        "load {:.0} ms, fast path {}",
        started.elapsed().as_secs_f64() * 1e3,
        tokenizer.has_fast_path()
    );
    tokenizer
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench_fast TOKENIZER_DIR TEXT_FILE [REPEAT]");
        return ExitCode::from(2);
    }
    let tokenizer = load(&args[1]);
    let text = String::from_utf8_lossy(&fs::read(&args[2]).expect("text")).into_owned();
    let repeat: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5);
    let (reference_ms, reference) =
        best(repeat, || tokenizer.encode_reference(&text, true).unwrap());
    tokenizer.set_segment_cache_bytes(0);
    let (fast_ms, fast) = best(repeat, || tokenizer.encode(&text, true).unwrap());
    assert_eq!(fast, reference);
    tokenizer.set_segment_cache_bytes(leleka_tokenizer::DEFAULT_SEGMENT_CACHE_BYTES);
    let started = Instant::now();
    let first = tokenizer.encode(&text, true).unwrap();
    let first_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(first, reference);
    let (warm_ms, warm) = best(repeat, || tokenizer.encode(&text, true).unwrap());
    assert_eq!(warm, reference);
    let (next_ms, _) = best(1, || tokenizer.encode(&next_turn(&text), true).unwrap());
    let (decode_ms, bytes) = best(repeat, || tokenizer.decode_bytes(&reference).unwrap());
    let (matches_ms, ok) = best(repeat, || tokenizer.decodes_to(&reference, text.as_bytes()));
    assert!(ok && bytes == text.as_bytes());
    report(&text, &reference, [reference_ms, fast_ms, first_ms, warm_ms, next_ms, decode_ms, matches_ms]);
    ExitCode::SUCCESS
}
