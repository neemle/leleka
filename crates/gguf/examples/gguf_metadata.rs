//! Print the metadata keys of a GGUF file with short values (arrays are summarised) and the tensor
//! shapes of block 0 plus the global tensors.
//!
//! Run: `cargo run --release -p leleka-gguf --example gguf_metadata -- <file.gguf> [--partial]`

use leleka_gguf::{Gguf, Limits, Value};
use std::fs::File;
use std::io::BufReader;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let partial = args.iter().any(|a| a == "--partial");
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: gguf_metadata <file.gguf> [--partial]");
        std::process::exit(2);
    };
    let file = File::open(path).unwrap_or_else(|e| fail(&format!("cannot open {path}: {e}")));
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let limits = Limits {
        check_data_range: !partial,
        ..Limits::default()
    };
    let gguf = Gguf::read_with_limits(BufReader::with_capacity(1 << 20, file), size, limits)
        .unwrap_or_else(|e| fail(&e.to_string()));
    println!(
        "GGUF version {}, {} metadata keys",
        gguf.version,
        gguf.metadata.len()
    );
    for (key, value) in &gguf.metadata {
        println!("{key} = {}", summarize(value));
    }
    println!("\ntensors (global and block 0):");
    for t in &gguf.tensors {
        if !t.name.starts_with("blk.") || t.name.starts_with("blk.0.") {
            println!("{:<34} {:<6} {:?}", t.name, t.tensor_type.name(), t.dims);
        }
    }
}

fn summarize(value: &Value) -> String {
    match value {
        Value::String(s) if s.len() > 160 => format!(
            "{:?}... ({} chars)",
            &s[..s.floor_char_boundary(160)],
            s.len()
        ),
        Value::String(s) => format!("{s:?}"),
        Value::Array(items) => {
            let sample: Vec<String> = items.iter().take(4).map(summarize).collect();
            format!(
                "[{} items: {}{}]",
                items.len(),
                sample.join(", "),
                if items.len() > 4 { ", ..." } else { "" }
            )
        }
        other => format!("{other:?}"),
    }
}

fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(1);
}
