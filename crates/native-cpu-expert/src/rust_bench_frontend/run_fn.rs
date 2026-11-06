//! Moved out of the parent module by STRA-338: fn run, fn run_modes, fn unbound_main.

#[allow(unused_imports)]
use super::*;

/// # Safety
/// Call ONLY at process entry before any thread or native CPU dispatch exists:
/// Original's absent-only setenv occurs here, before the actual stream factory.
/// `create_gpu` must create an actual stream and bind the declared owned methods.
pub unsafe fn run<G: ParityGpu>(args: &[String], create_gpu: impl FnOnce() -> std::result::Result<G, String>) -> i32 {
    // SAFETY: `stdout` is glibc's FILE* global, read by value; unbuffering it before any output is the documented single-threaded entry.
    unsafe {
        setvbuf(stdout, std::ptr::null_mut(), 2, 0);
    }
    if args.len() < 2 {
        eprint!("{USAGE}");
        return 2;
    }
    // SAFETY: NUL-terminated literals; setenv races with other threads' getenv, so this relies on this fn's contract (process entry);
    // rust_bench_cuda::main sets the variable first, so the branch is dead there (see its SAFETY note).
    if std::env::var_os("STRATA_IQ_MT_MIN").is_none() {
        if unsafe { setenv(c"STRATA_IQ_MT_MIN".as_ptr(), c"1".as_ptr(), 1) } != 0 {
            eprintln!("native_expert_parity: setenv failed");
            return 1;
        }
    }
    let mut gpu = match create_gpu() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native_expert_parity: {e}");
            return 1;
        }
    };
    let result = run_modes(args, &mut gpu);
    let close = gpu.close();
    match (result, close) {
        (Err(e), _) | (Ok(_), Err(e)) => {
            eprintln!("native_expert_parity: {e}");
            1
        }
        (Ok(failures), Ok(())) => {
            report!("native_expert_parity: %d failures\n", failures as c_int);
            i32::from(failures != 0)
        }
    }
}
pub(super) fn run_modes<G: ParityGpu>(args: &[String], gpu: &mut G) -> std::result::Result<usize, String> {
    match args[1].as_str() {
        "--q5_1-min" => check_q5_one(gpu),
        "--bf16-embd" => check_bf16(gpu),
        "--synthetic" => {
            let mut failures = 0;
            for (i, arg) in args.iter().enumerate().skip(2) {
                let (gu, dn) = arg.split_once('/').map_or((-1, -1), |(g, d)| (type_of(g), type_of(d)));
                let format = if gu < 0 || dn < 0 { Err(String::new()) } else { native_fmt(gu, dn) };
                let f = match format {
                    Ok(f) if gpu::expert_supported(f.gu, f.down, H, FF) => f,
                    Ok(_) => {
                        let arg = CString::new(arg.as_str()).map_err(|_| "argument contains NUL")?;
                        report!("%s: not a pair the GPU expert kernels take\n", arg.as_ptr());
                        failures += 1;
                        continue;
                    }
                    Err(e) => {
                        let arg = CString::new(arg.as_str()).map_err(|_| "argument contains NUL")?;
                        let err = CString::new(if e.is_empty() {
                            "not a pair the GPU expert kernels take".into()
                        } else {
                            e
                        })
                        .unwrap();
                        report!("%s: %s\n", arg.as_ptr(), err.as_ptr());
                        failures += 1;
                        continue;
                    }
                };
                let blob = numerical(bench::synthetic_blob(&f, i as u32))?;
                failures += check_blob(&f, &blob, i as u32, "synthetic", gpu)?;
            }
            Ok(failures)
        }
        path => {
            let model = model::Model::open(path)?;
            let layers = if args.len() == 2 {
                vec![0, 1, 2, 3, 20, 47]
            } else {
                args[2..].iter().map(|v| crate::rust_simd::atoi(v)).collect()
            };
            let mut failures = 0;
            for layer in layers {
                let Some((g, d)) = model.kinds(layer) else {
                    report!("layer %d: no expert tensors\n", layer as c_int);
                    failures += 1;
                    continue;
                };
                let f = match native_fmt(g, d) {
                    Ok(f) => f,
                    Err(e) => {
                        let err = CString::new(e).unwrap();
                        report!("layer %d: %s\n", layer as c_int, err.as_ptr());
                        failures += 1;
                        continue;
                    }
                };
                let blob = model.expert(layer, &f)?;
                failures += check_blob(&f, &blob, layer as u32, &format!("layer {layer}"), gpu)?;
            }
            Ok(failures)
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
