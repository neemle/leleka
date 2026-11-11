//! Tokenize text with the vocabulary of a GGUF file and print the ids.
//!
//! Run: `cargo run --release -p leleka-tokenizer --example gguf_tokenize -- <model.gguf> [--special] [--json]
//! [text...]`
//! With no text arguments, every line of standard input is tokenized. `--json` prints one JSON array of
//! ids per line (for comparing with llama.cpp's `/tokenize`); `--special` parses special-token text.
//! `--info` prints the special tokens of the vocabulary and exits.

use leleka_gguf::Gguf;
use leleka_tokenizer::gguf_bpe::GgufBpe;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: gguf_tokenize <model.gguf> [--special] [--json] [--info] [text...]");
        std::process::exit(2);
    }
    let path = args.remove(0);
    let special = flag(&mut args, "--special");
    let json = flag(&mut args, "--json");
    let info = flag(&mut args, "--info");

    let (gguf, tok) = load(&path);
    if info {
        print_specials(&gguf, &tok);
        return;
    }
    let run = |text: &str| print_ids(&tok, text, special, json);
    if args.is_empty() {
        for line in std::io::stdin().lock().lines() {
            run(&line.expect("stdin"));
        }
    } else {
        for text in &args {
            run(text);
        }
    }
}

fn flag(args: &mut Vec<String>, name: &str) -> bool {
    let before = args.len();
    args.retain(|a| a != name);
    args.len() != before
}

fn load(path: &str) -> (Gguf, GgufBpe) {
    let size = std::fs::metadata(path).expect("model file").len();
    let t = Instant::now();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(Path::new(path)).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let tok = GgufBpe::from_gguf(&gguf).expect("tokenizer");
    eprintln!(
        "tokenizer: {} tokens, loaded in {:.2} s (bos {:?}, eos {:?}, pad {:?})",
        tok.vocab_size(),
        t.elapsed().as_secs_f64(),
        tok.bos,
        tok.eos,
        tok.pad
    );
    (gguf, tok)
}

fn print_specials(gguf: &Gguf, tok: &GgufBpe) {
    let types = gguf
        .get("tokenizer.ggml.token_type")
        .and_then(leleka_gguf::Value::as_array)
        .expect("token types");
    for id in 0..tok.vocab_size() as u32 {
        if tok.is_special(id) {
            println!(
                "{id}\t{:?}\t{}",
                types[id as usize],
                tok.token_text(id).unwrap_or("")
            );
        }
    }
}

fn print_ids(tok: &GgufBpe, text: &str, special: bool, json: bool) {
    let ids = tok.encode(text, special);
    if json {
        println!(
            "[{}]",
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
        );
    } else {
        println!("{ids:?}  ->  {:?}", tok.decode(&ids));
    }
}
