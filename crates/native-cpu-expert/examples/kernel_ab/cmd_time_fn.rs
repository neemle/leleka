//! Moved out of the parent module by STRA-338: fn cmd_time.

#[allow(unused_imports)]
use super::*;

/// `kernel_ab time ...`: one fresh process, one case, the resident and the streamed regime, JSON written by tmp +
/// rename. Exit codes as `kab time`: 0 ok; 1 usage / refused input; 3 a regime kept no slice or a slice migrated off
/// the pin; 4 the final output differs.
pub(super) fn cmd_time(args: &[String]) -> Result<ExitCode, String> {
    let p = prepare_time_run(args)?;
    let (pool, want) = first_call(&p.tc.case)?;
    let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
    let output_sha = f32_bits_sha(&want);
    let buffers = fill_buffers(&p.tc.case, &p.plan);
    let copies = buffers.copies(&p.plan);
    let mut timed = buffers.timed(pool, p.tc.case.header)?;
    let m = measure(&p.t, &p.plan, &mut timed, &copies, &want_bits)?;
    let end = read_pin_end(&p.start, p.t.pin);
    let report = TimeReport { p: &p, end: &end, m: &m, output_sha: &output_sha };
    write_time_json(&p.t.out, &render_time_json(&report))?;
    print_time_summary(&p, &m);
    Ok(time_exit_code(&p.t, &m))
}

fn print_time_summary(p: &Prepared, m: &Measured) {
    println!(
        "kernel_ab time: case={} tree={} pin={} slices={} resident_kept={} streamed_kept={} K={} out={}",
        p.t.case,
        p.tree,
        p.t.pin,
        p.t.slices,
        m.regimes.kept_res,
        m.regimes.kept_stm,
        p.plan.copies_k,
        p.t.out.display()
    );
}

/// Writes the JSON to `<out>.tmp` and renames it over `out`.
fn write_time_json(out: &Path, json: &str) -> Result<(), String> {
    let tmp = PathBuf::from(format!("{}.tmp", out.display()));
    fs::write(&tmp, json.as_bytes()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, out).map_err(|e| format!("rename to {}: {e}", out.display()))
}

/// 3 when a regime kept no slice or a slice migrated off the pin; 4 when the final output differs; else 0.
fn time_exit_code(t: &TimeArgs, m: &Measured) -> ExitCode {
    if !m.regimes.all_ok {
        eprintln!("kernel_ab time: a regime has no kept slice or a slice migrated off CPU {}", t.pin);
        return ExitCode::from(3);
    }
    if !m.final_same {
        eprintln!("kernel_ab time: the final output differs from the first call's");
        return ExitCode::from(4);
    }
    ExitCode::SUCCESS
}
