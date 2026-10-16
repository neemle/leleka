//! Tokenize one user prompt per line into a Qwen chat turn with thinking off (the template's
//! `enable_thinking=false` generation prompt), printing one comma-separated token-ID line per prompt.
//!
//! `cargo run -p leleka-tokenizer --example chat_tokens -- TOKENIZER_DIR PROMPTS.txt`
//!
//! Used to feed the same token IDs to the Original (`strata generate --tokens-file`) and to the port in
//! paired laptop runs (docs/laptop-profile.md). Blank lines and lines starting with `#` are skipped.

use std::{env, fs, path::Path, process::ExitCode};

use leleka_tokenizer::Tokenizer;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: chat_tokens TOKENIZER_DIR PROMPTS.txt");
        return ExitCode::from(2);
    }
    let tokenizer = match Tokenizer::from_assets(Path::new(&args[1])) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat_tokens: tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let text = match fs::read_to_string(&args[2]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat_tokens: {}: {e}", args[2]);
            return ExitCode::FAILURE;
        }
    };
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let turn = format!(
            "<|im_start|>user\n{line}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        match tokenizer.encode(&turn, true) {
            Ok(ids) => {
                let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
                println!("{}", ids.join(","));
            }
            Err(e) => {
                eprintln!("chat_tokens: encode: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
