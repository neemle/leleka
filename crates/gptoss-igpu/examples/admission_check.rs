//! The memory admission of the GPU prefill: with a probe that reports too little memory the prompt must go
//! down the CPU path (no GPU timings, one refusal counted); with plenty it must use the GPU.
//!
//! Run: `cargo run --release -p leleka-gptoss-igpu --example admission_check -- <model.gguf>`

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::mapping::Mapping;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, PrefillAccelerator, State};
use leleka_gptoss_igpu::GpuPrefill;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

fn load_model(path: &Path) -> Model {
    let size = std::fs::metadata(path).expect("model file").len();
    let gguf = Gguf::read(
        BufReader::with_capacity(1 << 20, File::open(path).expect("open")),
        size,
    )
    .expect("valid GGUF");
    Model::load(
        std::sync::Arc::new(Mapping::open(path).expect("map model")),
        &gguf,
        Dispatch::from_env().expect("kernel level"),
        4,
    )
    .expect("load model")
}

/// Prefill the prompt with a probe that reports `available` bytes and print what the admission did.
fn run_with_memory(label: &str, available: u64, model: &Model, prompt: &[u32]) {
    let mut accel = GpuPrefill::new()
        .expect("a GPU")
        .with_memory_probe(Box::new(move || Some(available)));
    let admitted = accel.admit(model, prompt.len());
    let mut state = State::new(&model.config, 64);
    let accelerate = leleka_gptoss::PrefillOffload {
        accelerator: &mut accel,
        min_tokens: 1,
    };
    let reuse = model
        .prefill_reuse_accelerated(&mut state, prompt, accelerate, &mut |_, _| true)
        .expect("prefill")
        .expect("not cancelled");
    println!(
        "{label}: admitted {admitted}, refused so far {}, GPU tokens {}, next token {}",
        accel.refused(),
        accel.timings().tokens,
        reuse.next
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let model = load_model(Path::new(&path));
    let prompt: Vec<u32> = (0..40u32).map(|i| 1000 + i * 37).collect();
    for (label, available) in [
        ("too little (100 MiB)", 100u64 << 20),
        ("plenty (64 GiB)", 64 << 30),
    ] {
        run_with_memory(label, available, &model, &prompt);
    }
}
