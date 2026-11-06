//! Build long chat prompts of exact token counts for the laptop benches (docs/laptop-profile.md): one
//! comma-separated token-ID line per requested size, written to `OUT_DIR/prompt-<tokens>.ids`.
//!
//! `cargo run -p leleka-tokenizer --example long_prompts -- TOKENIZER_DIR CORPUS.txt OUT_DIR 8192 32768 ...`
//!
//! The prompt is one Qwen user turn (thinking off): a short preamble, a slice of the corpus (any text; the
//! benches use this repository's sources and documents, an agent-shaped context) cut so that the whole prompt has
//! exactly the requested number of tokens, and a closing question. Token boundaries between the three parts
//! are not merged (each part is encoded alone), which is irrelevant for throughput measurements.

use std::{env, fs, path::Path, process::ExitCode};

use leleka_tokenizer::Tokenizer;

const PREAMBLE: &str = "<|im_start|>user\nBelow is part of a code base with its documentation. Read it, then answer \
    the question at the end.\n\n";
const QUESTION: &str = "\n\nQuestion: In four or five sentences, which component of the text above looks the most \
    performance critical, and why? Mention one concrete \
    risk.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: long_prompts TOKENIZER_DIR CORPUS.txt OUT_DIR TOKENS...");
        return ExitCode::from(2);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("long_prompts: {e}");
            ExitCode::FAILURE
        }
    }
}

fn encode(tokenizer: &Tokenizer, text: &str, special: bool) -> Result<Vec<u32>, String> {
    tokenizer
        .encode(text, special)
        .map_err(|e| format!("encode: {e}"))
}

fn run(args: &[String]) -> Result<(), String> {
    let tokenizer = Tokenizer::from_assets(Path::new(&args[1])).map_err(|e| format!("tokenizer: {e}"))?;
    let corpus = fs::read_to_string(&args[2]).map_err(|e| format!("{}: {e}", args[2]))?;
    let out_dir = Path::new(&args[3]);
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", args[3]))?;
    let head = encode(&tokenizer, PREAMBLE, true)?;
    let tail = encode(&tokenizer, QUESTION, true)?;
    let body = encode(&tokenizer, &corpus, false)?;
    eprintln!(
        "long_prompts: corpus {} bytes = {} tokens",
        corpus.len(),
        body.len()
    );
    for size in &args[4..] {
        write_prompt(out_dir, size, [&head, &body, &tail])?;
    }
    Ok(())
}

/// One prompt of exactly `size` tokens: the head, as much of the body as fits, the tail.
fn write_prompt(out_dir: &Path, size: &str, [head, body, tail]: [&[u32]; 3]) -> Result<(), String> {
    let size: usize = size.parse().map_err(|_| format!("bad size {size}"))?;
    let room = size
        .checked_sub(head.len() + tail.len())
        .ok_or("size below the fixed parts")?;
    if room > body.len() {
        return Err(format!(
            "corpus has {} tokens, {size} needs {room}",
            body.len()
        ));
    }
    let ids: Vec<String> = head
        .iter()
        .chain(&body[..room])
        .chain(tail)
        .map(u32::to_string)
        .collect();
    let path = out_dir.join(format!("prompt-{size}.ids"));
    fs::write(&path, ids.join(",") + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("long_prompts: {} ({} tokens)", path.display(), ids.len());
    Ok(())
}
