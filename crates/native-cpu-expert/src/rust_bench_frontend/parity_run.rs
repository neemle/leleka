//! Running the parity bench: the synthetic and layer modes, the formats, `unbound_main` and `run`.
//! Apart from `numerical` and `float_reference`, which hold the references the run compares to.

use super::{
    CString, FF, H, NativeFormat, ParityGpu, USAGE, bench, c_int, check_bf16, check_blob, check_q5_one, gpu, model,
    native_fmt, numerical, printf, setenv, setvbuf, stdout, type_of,
};

/// # Safety
/// Call ONLY at process entry before any thread or native CPU dispatch exists:
/// Original's absent-only setenv occurs here, before the actual stream factory.
/// `create_gpu` must create an actual stream and bind the declared owned methods.
pub unsafe fn run<G: ParityGpu>(args: &[String], create_gpu: impl FnOnce() -> std::result::Result<G, String>) -> i32 {
    // SAFETY: `stdout` is glibc's FILE* global, read by value; unbuffering it before any output is the documented
    // single-threaded entry.
    unsafe {
        setvbuf(stdout, std::ptr::null_mut(), 2, 0);
    }
    if args.len() < 2 {
        eprint!("{USAGE}");
        return 2;
    }
    // SAFETY: this fn's contract (process entry) is the contract of `default_iq_mt_min`.
    if !unsafe { default_iq_mt_min() } {
        return 1;
    }
    let mut gpu = match create_gpu() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native_expert_parity: {e}");
            return 1;
        }
    };
    let result = run_modes(args, &mut gpu);
    finish(result, gpu.close())
}

/// Sets STRATA_IQ_MT_MIN=1 when it is absent; false (after the message) when setenv fails.
///
/// # Safety
/// Process entry only: setenv races with other threads' getenv.
unsafe fn default_iq_mt_min() -> bool {
    // SAFETY: NUL-terminated literals; the caller guarantees no other thread exists yet. rust_bench_cuda::main sets
    // the variable first, so the branch is dead there (see its SAFETY note).
    let absent = crate::settings::var_os("STRATA_IQ_MT_MIN").is_none();
    if absent && unsafe { setenv(c"STRATA_IQ_MT_MIN".as_ptr(), c"1".as_ptr(), 1) } != 0 {
        eprintln!("native_expert_parity: setenv failed");
        return false;
    }
    true
}

fn finish(result: std::result::Result<usize, String>, close: std::result::Result<(), String>) -> i32 {
    match (result, close) {
        (Err(e), _) | (Ok(_), Err(e)) => {
            eprintln!("native_expert_parity: {e}");
            1
        }
        (Ok(failures), Ok(())) => {
            report!(
                "native_expert_parity: %d failures
",
                failures as c_int
            );
            i32::from(failures != 0)
        }
    }
}
pub(super) fn run_modes<G: ParityGpu>(args: &[String], gpu: &mut G) -> std::result::Result<usize, String> {
    match args[1].as_str() {
        "--q5_1-min" => check_q5_one(gpu),
        "--bf16-embd" => check_bf16(gpu),
        "--synthetic" => run_synthetic(args, gpu),
        path => run_layers(path, args, gpu),
    }
}
fn run_synthetic<G: ParityGpu>(args: &[String], gpu: &mut G) -> std::result::Result<usize, String> {
    let mut failures = 0;
    for (i, arg) in args.iter().enumerate().skip(2) {
        let Some(f) = synthetic_format(arg)? else {
            failures += 1;
            continue;
        };
        let blob = numerical(bench::synthetic_blob(&f, i as u32))?;
        failures += check_blob(&f, &blob, i as u32, "synthetic", gpu)?;
    }
    Ok(failures)
}
/// The format named by a `GU/DOWN` argument; None (after the report) when it names no pair the GPU kernels take.
fn synthetic_format(arg: &str) -> std::result::Result<Option<NativeFormat>, String> {
    let (gu, dn) = arg.split_once('/').map_or((-1, -1), |(g, d)| (type_of(g), type_of(d)));
    let format = if gu < 0 || dn < 0 { Err(String::new()) } else { native_fmt(gu, dn) };
    match format {
        Ok(f) if gpu::expert_supported(f.gu, f.down, H, FF) => Ok(Some(f)),
        Ok(_) => {
            let arg = CString::new(arg).map_err(|_| "argument contains NUL")?;
            report!(
                "%s: not a pair the GPU expert kernels take
",
                arg.as_ptr()
            );
            Ok(None)
        }
        Err(e) => {
            let arg = CString::new(arg).map_err(|_| "argument contains NUL")?;
            let msg = if e.is_empty() { "not a pair the GPU expert kernels take".into() } else { e };
            let err = CString::new(msg).unwrap();
            report!(
                "%s: %s
",
                arg.as_ptr(),
                err.as_ptr()
            );
            Ok(None)
        }
    }
}
fn run_layers<G: ParityGpu>(path: &str, args: &[String], gpu: &mut G) -> std::result::Result<usize, String> {
    let model = model::Model::open(path)?;
    let layers = if args.len() == 2 {
        vec![0, 1, 2, 3, 20, 47]
    } else {
        args[2..].iter().map(|v| crate::rust_simd::atoi(v)).collect()
    };
    let mut failures = 0;
    for layer in layers {
        let Some(f) = layer_format(&model, layer) else {
            failures += 1;
            continue;
        };
        let blob = model.expert(layer, &f)?;
        failures += check_blob(&f, &blob, layer as u32, &format!("layer {layer}"), gpu)?;
    }
    Ok(failures)
}
/// The format of a layer's expert tensors; None (after the report) when it has none or the pair is unusable.
fn layer_format(model: &model::Model, layer: i32) -> Option<NativeFormat> {
    let Some((g, d)) = model.kinds(layer) else {
        report!(
            "layer %d: no expert tensors
",
            layer as c_int
        );
        return None;
    };
    match native_fmt(g, d) {
        Ok(f) => Some(f),
        Err(e) => {
            let err = CString::new(e).unwrap();
            report!(
                "layer %d: %s
",
                layer as c_int,
                err.as_ptr()
            );
            None
        }
    }
}
/// Explicit executable linkage refusal until Root supplies a genuine driver
/// stream factory. No benchmark check, failure count or GPU value is invented.
pub fn unbound_main() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprint!("{USAGE}");
        2
    } else {
        eprintln!("native_expert_parity: source-unresolved genuine CUDA ParityGpu binding; no benchmark executed");
        1
    }
}
