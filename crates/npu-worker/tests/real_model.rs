//! End to end with the real gpt-oss-20b file: spawn the NPU-prefill worker (every prompt of at least one
//! token goes through the NPU service), speak the line protocol to it. The continuation after a cached prefix
//! exercises the NPU path continuing from keys and values the CPU decoder produced.
//!
//! Needs `LELEKA_GPTOSS_GGUF` (the model, about 12 GB) and `LELEKA_OPENVINO_ROOT` (the unpacked OpenVINO archive),
//! and `leleka-npu-service` built next to the worker; skipped otherwise. `LELEKA_OPENVINO_DEVICE` defaults to NPU.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

const PROMPT: [u32; 5] = [976, 9029, 328, 10128, 382];
/// llama.cpp's first greedy token after "The capital of France is" (later tokens are near-ties that
/// tiny numeric differences flip).
const FIRST_TOKEN: u32 = 12650;

/// The command line that serves `model` with every prompt of at least one token on the NPU.
fn worker_args<'a>(model: &'a str, root: &'a str, device: &'a str) -> [&'a str; 14] {
    [
        "--serve",
        "--model",
        model,
        "--threads",
        "4",
        "--ctx",
        "512",
        "--no-warm",
        "--openvino-root",
        root,
        "--npu-device",
        device,
        "--npu-min-tokens",
        "1",
    ]
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
}

impl Worker {
    fn start(model: &str) -> Self {
        let root = std::env::var("LELEKA_OPENVINO_ROOT").expect("LELEKA_OPENVINO_ROOT");
        let device = std::env::var("LELEKA_OPENVINO_DEVICE").unwrap_or_else(|_| "NPU".into());
        let mut child = Command::new(env!("CARGO_BIN_EXE_leleka-npu-worker"))
            .args(worker_args(model, &root, &device))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn the worker");
        let stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).expect("READY line");
        assert_eq!(line.trim_end(), "READY 512 stop");
        Self {
            child,
            stdin,
            stdout,
        }
    }

    /// Send one GEN line; return the generated tokens and the DONE line.
    fn generate(&mut self, max_new: u32, prompt: &[u32]) -> (Vec<u32>, String, usize) {
        let ids: Vec<String> = prompt.iter().map(u32::to_string).collect();
        writeln!(self.stdin, "GEN {max_new} {}", ids.join(",")).unwrap();
        self.stdin.flush().unwrap();
        let (mut tokens, mut reused) = (Vec::new(), 0);
        loop {
            let mut line = String::new();
            assert!(
                self.stdout.read_line(&mut line).unwrap() > 0,
                "worker exited"
            );
            let line = line.trim_end().to_owned();
            if let Some(t) = line.strip_prefix("T ") {
                tokens.push(t.parse().unwrap());
            } else if let Some(n) = line.strip_prefix("REUSED ") {
                reused = n.parse().unwrap();
            } else if line.starts_with("DONE ") {
                return (tokens, line, reused);
            } else {
                assert!(line.starts_with("PP "), "unexpected line {line:?}");
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

#[test]
fn the_npu_worker_serves_prompts_and_continues_from_a_cached_prefix() {
    let (Ok(model), Ok(_)) = (
        std::env::var("LELEKA_GPTOSS_GGUF"),
        std::env::var("LELEKA_OPENVINO_ROOT"),
    ) else {
        eprintln!(
            "skipped: set LELEKA_GPTOSS_GGUF and LELEKA_OPENVINO_ROOT (and build leleka-npu-service) to run this test"
        );
        return;
    };
    let mut worker = Worker::start(&model);
    let tokens = first_prompt_is_served(&mut worker);
    cached_prefix_is_reused(&mut worker, &tokens);

    // a different prompt shares one token and still works after the reuse
    let (tokens, _, reused) = worker.generate(3, &[976, 9029]);
    assert_eq!(tokens.len(), 3);
    assert_eq!(reused, 1);
}

/// The whole prompt is prefilled on the NPU; returns the generated tokens.
fn first_prompt_is_served(worker: &mut Worker) -> Vec<u32> {
    let (tokens, done, reused) = worker.generate(16, &PROMPT);
    assert_eq!(tokens.len(), 16);
    assert_eq!(tokens[0], FIRST_TOKEN);
    assert_eq!(reused, 0);
    let fields: Vec<&str> = done.split_whitespace().collect();
    assert_eq!(&fields[1..3], ["16", "5"], "{done}");
    assert_eq!(fields[5], "length");
    tokens
}

/// The prompt plus the first four generated tokens: the cached prefix is reused and the NPU path computes
/// only the last token on top of keys and values it did not produce. The numbers differ slightly from
/// the CPU's, so near-tie tokens may differ; the count and the reuse are what is checked.
fn cached_prefix_is_reused(worker: &mut Worker, tokens: &[u32]) {
    let mut longer = PROMPT.to_vec();
    longer.extend_from_slice(&tokens[..4]);
    let (continued, done, reused) = worker.generate(12, &longer);
    assert_eq!(reused, longer.len() - 1, "{done}");
    assert_eq!(continued.len(), 12);
}
