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

const PREAMBLE: &str = "<|im_start|>user\nBelow is part of a code base with its documentation. Read it, then answer the question at the end.\n\n";
const QUESTION: &str = "\n\nQuestion: In four or five sentences, which component of the text above looks the most performance critical, and why? Mention one concrete risk.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: long_prompts TOKENIZER_DIR CORPUS.txt OUT_DIR TOKENS...");
        return ExitCode::from(2);
    }
    let tokenizer = match Tokenizer::from_assets(Path::new(&args[1])) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("long_prompts: tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let corpus = match fs::read_to_string(&args[2]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("long_prompts: {}: {e}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    let out_dir = Path::new(&args[3]);
    if let Err(e) = fs::create_dir_all(out_dir) {
        eprintln!("long_prompts: {}: {e}", args[3]);
        return ExitCode::FAILURE;
    }
    let encode = |text: &str, special: bool| {
        tokenizer
            .encode(text, special)
            .map_err(|e| format!("encode: {e}"))
    };
    let run = || -> Result<(), String> {
        let head = encode(PREAMBLE, true)?;
        let tail = encode(QUESTION, true)?;
        let body = encode(&corpus, false)?;
        eprintln!(
            "long_prompts: corpus {} bytes = {} tokens",
            corpus.len(),
            body.len()
        );
        for size in &args[4..] {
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
                .chain(&tail)
                .map(u32::to_string)
                .collect();
            let path = out_dir.join(format!("prompt-{size}.ids"));
            fs::write(&path, ids.join(",") + "\n")
                .map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!("long_prompts: {} ({} tokens)", path.display(), ids.len());
        }
        Ok(())
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("long_prompts: {e}");
            ExitCode::FAILURE
        }
    }
}
