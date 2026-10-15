//! The service process against an f64 reference, with the real gpt-oss weights on a real OpenVINO device.
//!
//! Needs `LELEKA_GPTOSS_GGUF` (the model) and `LELEKA_OPENVINO_ROOT` (the unpacked OpenVINO archive, the folder
//! that holds `runtime`); skipped otherwise. `LELEKA_OPENVINO_DEVICE` picks the device (default `NPU`; `CPU`
//! works on any machine). The reference dequantizes the weights independently of the service's expansion
//! (halves of the E2M1 values times the E8M0 power of two) and multiplies in f64.

use leleka_gguf::{Gguf, TensorType};
use leleka_shm::Shared;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 31);
    let man = f64::from(bits & 1023);
    sign * if exp == 0 {
        man * 2f64.powi(-24)
    } else {
        (1.0 + man / 1024.0) * 2f64.powi(exp - 15)
    }
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((exp as u16) << 10) | (((b & 0x7F_FFFF) >> 13) as u16)
}

struct Env {
    model: PathBuf,
    root: PathBuf,
    device: String,
}

fn env() -> Option<Env> {
    let model = PathBuf::from(std::env::var("LELEKA_GPTOSS_GGUF").ok()?);
    let root = PathBuf::from(std::env::var("LELEKA_OPENVINO_ROOT").ok()?);
    let device = std::env::var("LELEKA_OPENVINO_DEVICE").unwrap_or_else(|_| "NPU".into());
    Some(Env {
        model,
        root,
        device,
    })
}

struct Service {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    shm: Shared,
    path: PathBuf,
}

impl Service {
    fn start(env: &Env) -> Self {
        let path = std::env::temp_dir().join(format!("leleka-npu-test-{}.shm", std::process::id()));
        let shm = Shared::create(&path, 64 << 20).unwrap();
        let bin = env.root.join("runtime/bin/intel64/Release");
        let tbb = env.root.join("runtime/3rdparty/tbb/bin");
        let search = std::env::join_paths([bin.clone(), tbb].into_iter().chain(
            std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
        ))
        .unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_leleka-npu-service"))
            .env("PATH", search)
            .args(["--openvino"])
            .arg(bin.join("openvino_c.dll"))
            .arg("--model")
            .arg(&env.model)
            .arg("--shm")
            .arg(&path)
            .args(["--device", &env.device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn the service");
        let stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(line.starts_with("READY"), "{line:?}");
        eprintln!("service: {}", line.trim_end());
        Self {
            child,
            stdin,
            stdout,
            shm,
            path,
        }
    }

    fn ask(&mut self, line: &str) -> String {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
        let mut answer = String::new();
        self.stdout.read_line(&mut answer).unwrap();
        answer.trim_end().to_owned()
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Dequantized rows `first..first + n` of the tensor `name`, as f64.
fn reference_rows(env: &Env, name: &str, first: usize, n: usize) -> (Vec<f64>, usize) {
    let file = std::fs::File::open(&env.model).unwrap();
    let size = file.metadata().unwrap().len();
    let g = Gguf::read(BufReader::new(file), size).unwrap();
    let t = g.tensor(name).unwrap();
    let k = t.dims[0] as usize;
    let map = leleka_shm::ReadMap::open(&env.model).unwrap();
    let all = map.as_bytes();
    assert!(!all.is_empty());
    let (block, per) = match t.tensor_type {
        TensorType::Q8_0 => (34usize, 32usize),
        TensorType::Mxfp4 => (17, 32),
        other => panic!("{other:?}"),
    };
    let row_bytes = k / per * block;
    let start = g.absolute_offset(t) as usize + first * row_bytes;
    let mut out = Vec::with_capacity(n * k);
    for row in 0..n {
        for b in 0..k / per {
            let at = start + row * row_bytes + b * block;
            match t.tensor_type {
                TensorType::Q8_0 => {
                    let scale = f16_to_f64(u16::from_le_bytes([all[at], all[at + 1]]));
                    out.extend(
                        all[at + 2..at + 34]
                            .iter()
                            .map(|q| scale * f64::from(*q as i8)),
                    );
                }
                _ => {
                    const HALVES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                    let scale = 2f64.powi(i32::from(all[at]) - 127);
                    let value = |code: u8| {
                        let m = HALVES[usize::from(code & 7)] * scale;
                        if code & 8 != 0 { -m } else { m }
                    };
                    let bytes = &all[at + 1..at + 17];
                    out.extend(bytes.iter().map(|b| value(b & 15)));
                    out.extend(bytes.iter().map(|b| value(b >> 4)));
                }
            }
        }
    }
    (out, k)
}

fn compare(
    env: &Env,
    svc: &mut Service,
    name: &str,
    expert: Option<usize>,
    rows: usize,
    seed: u64,
) {
    let info_dims = {
        let file = std::fs::File::open(&env.model).unwrap();
        let size = file.metadata().unwrap().len();
        Gguf::read(BufReader::new(file), size)
            .unwrap()
            .tensor(name)
            .unwrap()
            .dims
            .clone()
    };
    let (n, first) = match expert {
        None => (info_dims[1..].iter().product::<u64>() as usize, 0),
        Some(e) => (info_dims[1] as usize, e * info_dims[1] as usize),
    };
    let (w, k) = reference_rows(env, name, first, n);
    let mut s = seed;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
    };
    let x: Vec<u16> = (0..rows * k).map(|_| f32_to_f16(rnd())).collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (in_off, out_off) = (0usize, 16 << 20);
    svc.shm.write(in_off, &bytes).unwrap();
    let e = expert.map_or("-".to_owned(), |e| e.to_string());
    let answer = svc.ask(&format!("MM {name} {e} {rows} {in_off} {out_off}"));
    assert!(answer.starts_with("OK"), "{name}: {answer}");
    let mut out = vec![0u8; rows * n * 2];
    svc.shm.read(out_off, &mut out).unwrap();
    // the service reports a boost of subnormal scales and appends one shift per column
    let shifted = answer.split_whitespace().nth(3) == Some("1");
    let mut shifts = vec![0u8; n];
    if shifted {
        svc.shm.read(out_off + rows * n * 2, &mut shifts).unwrap();
    }
    let (mut num, mut den, mut worst) = (0f64, 0f64, 0f64);
    let mut by_eighth = [(0f64, 0f64); 8];
    for r in 0..rows {
        for c in 0..n {
            let want: f64 = (0..k)
                .map(|i| f16_to_f64(x[r * k + i]) * w[c * k + i])
                .sum();
            let raw = f16_to_f64(u16::from_le_bytes([
                out[(r * n + c) * 2],
                out[(r * n + c) * 2 + 1],
            ]));
            let got = raw / 2f64.powi(i32::from(shifts[c]));
            num += (got - want) * (got - want);
            den += want * want;
            worst = worst.max((got - want).abs());
            by_eighth[c * 8 / n].0 += (got - want) * (got - want);
            by_eighth[c * 8 / n].1 += want * want;
        }
    }
    let rel = (num / den).sqrt();
    let shown: Vec<String> = by_eighth
        .iter()
        .map(|(a, b)| format!("{:.1e}", (a / b.max(1e-30)).sqrt()))
        .collect();
    eprintln!(
        "{name} expert {expert:?} rows {rows}: relative rms error {rel:.2e}, worst abs {worst:.3e}, shifted columns {}, {answer}\n  error by eighth of the columns: {}",
        shifts.iter().filter(|s| **s > 0).count(),
        shown.join(" ")
    );
    assert!(rel < 5e-3, "{name}: relative rms error {rel}");
}

#[test]
fn products_match_the_dequantized_reference() {
    let Some(env) = env() else {
        eprintln!("skipped: set LELEKA_GPTOSS_GGUF and LELEKA_OPENVINO_ROOT");
        return;
    };
    let mut svc = Service::start(&env);
    assert_eq!(svc.ask("PING"), "PONG");
    // Q8_0 attention weights, a row count that is not a bucket
    compare(&env, &mut svc, "blk.0.attn_k.weight", None, 37, 1);
    compare(&env, &mut svc, "blk.0.attn_q.weight", None, 37, 5);
    compare(&env, &mut svc, "blk.0.attn_output.weight", None, 37, 6);
    // MXFP4 experts: two different experts, then the first again (reload), another row count
    compare(&env, &mut svc, "blk.2.ffn_down_exps.weight", Some(5), 70, 2);
    compare(&env, &mut svc, "blk.2.ffn_down_exps.weight", Some(9), 70, 3);
    compare(&env, &mut svc, "blk.2.ffn_down_exps.weight", Some(5), 33, 4);
    // errors are replies, not crashes
    assert!(svc.ask("MM blk.0.nope.weight - 4 0 8").starts_with("ERR"));
    assert!(
        svc.ask("MM blk.0.attn_k.weight - 5000 0 8")
            .starts_with("ERR")
    );
    assert_eq!(svc.ask("PING"), "PONG");
}
