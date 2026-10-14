//! Teacher-forced log-probabilities: feed a fixed token sequence and write, after every position, the
//! top-N log-probabilities of the next token (one JSON object per line), for comparison with another
//! implementation fed the same tokens.
//!
//! Run: `cargo run --release -p leleka-gptoss --example dump_logprobs -- <model.gguf> <ids.txt> <out.jsonl> [threads] [top_n]`
//! `ids.txt` holds comma-separated token ids. Line `i` of the output describes the distribution after
//! token `i` (so it predicts token `i + 1`): `{"pos":i,"next":<id of token i+1 or null>,"top":[[id,logprob],...]}`.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: dump_logprobs <model.gguf> <ids.txt> <out.jsonl> [threads] [top_n]");
        std::process::exit(2);
    }
    let ids: Vec<u32> = std::fs::read_to_string(&args[1])
        .expect("ids file")
        .trim()
        .split(',')
        .map(|s| s.trim().parse().expect("token id"))
        .collect();
    let threads: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let top_n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);

    let path = Path::new(&args[0]);
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(path).expect("open")),
        size,
    )
    .expect("valid GGUF");
    let model = Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        threads,
    )
    .expect("load model");
    let mut state = State::new(&model.config, ids.len() + 1);
    let mut out = BufWriter::new(File::create(&args[2]).expect("output file"));
    for (pos, token) in ids.iter().enumerate() {
        model.forward(&mut state, *token, pos).expect("forward");
        let max = state
            .logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let z: f64 = state
            .logits
            .iter()
            .map(|l| f64::from(l - max).exp())
            .sum::<f64>();
        let mut order: Vec<usize> = (0..state.logits.len()).collect();
        order.sort_by(|a, b| state.logits[*b].total_cmp(&state.logits[*a]).then(a.cmp(b)));
        let top: Vec<String> = order
            .iter()
            .take(top_n)
            .map(|i| format!("[{},{:.6}]", i, f64::from(state.logits[*i] - max) - z.ln()))
            .collect();
        let next = ids
            .get(pos + 1)
            .map_or("null".to_owned(), |n| n.to_string());
        writeln!(
            out,
            "{{\"pos\":{pos},\"next\":{next},\"top\":[{}]}}",
            top.join(",")
        )
        .expect("write");
    }
    eprintln!("wrote {} positions", ids.len());
}
