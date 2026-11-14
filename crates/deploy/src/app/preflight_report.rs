//! `leleka preflight` and the sealed-archive probe: the host checks and the JSON plan.

use leleka_obs::time::{Clock as _, SystemClock};
use super::{Context, Report, Step, UpOptions, Value, gather, json};

/// `leleka seal-probe FILE`: the archive copy of `leleka run` on any file, and the proof that the memfd equals the
/// file.
#[cfg(unix)]
pub(super) fn seal_probe(file: &std::path::Path) -> i32 {
    let started = SystemClock.now();
    let (memfd, _identity, report) =
        match crate::sealed::seal_file_report(file, None, &mut sealing_progress) {
            Ok(done) => done,
            Err(message) => {
                eprintln!("leleka seal-probe: {message}");
                return 1;
            }
        };
    let sealed_s = started.elapsed().as_secs_f64();
    let length = memfd.metadata().map_or(0, |m| m.len());
    let source = match std::fs::File::open(file) {
        Ok(f) => f,
        Err(error) => {
            eprintln!("leleka seal-probe: {error}");
            return 1;
        }
    };
    let (a, b) = match digests_of(&memfd, &source, length) {
        Ok(pair) => pair,
        Err(offset) => {
            eprintln!("leleka seal-probe: read failed at {offset}");
            return 1;
        }
    };
    print_probe(file, length, (report.strategy.as_str(), sealed_s), (&a, &b));
    i32::from(a != b)
}

#[cfg(unix)]
fn sealing_progress(done: u64, total: u64) {
    eprintln!(
        "sealing: {:.1} of {:.1} GiB",
        done as f64 / 1073741824.0,
        total as f64 / 1073741824.0
    );
}

/// The SHA-256 of the memfd and of the file, read side by side; `Err` is the offset where a read failed.
#[cfg(unix)]
fn digests_of(
    memfd: &std::fs::File,
    source: &std::fs::File,
    length: u64,
) -> Result<(String, String), u64> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::FileExt;
    let (mut from_memfd, mut from_file) = (Sha256::new(), Sha256::new());
    let mut block = vec![0u8; 8 << 20];
    let mut other = vec![0u8; 8 << 20];
    let mut offset = 0u64;
    while offset < length {
        let n = (length - offset).min(block.len() as u64) as usize;
        if memfd.read_exact_at(&mut block[..n], offset).is_err()
            || source.read_exact_at(&mut other[..n], offset).is_err()
        {
            return Err(offset);
        }
        from_memfd.update(&block[..n]);
        from_file.update(&other[..n]);
        offset += n as u64;
    }
    Ok((
        hex::encode(from_memfd.finalize()),
        hex::encode(from_file.finalize()),
    ))
}

/// The one line of the probe: how the copy was read, how long it took and whether the two digests agree.
#[cfg(unix)]
fn print_probe(
    file: &std::path::Path,
    length: u64,
    (strategy, sealed_s): (&str, f64),
    (a, b): (&str, &str),
) {
    println!(
        "seal-probe {} bytes {} read={} sealed in {:.1} s ({:.0} MB/s) sha256(memfd)={} sha256(file)={} {}",
        file.display(),
        length,
        strategy,
        sealed_s,
        length as f64 / sealed_s.max(1e-9) / 1e6,
        a,
        b,
        if a == b { "IDENTICAL" } else { "DIFFERENT" }
    );
}

#[cfg(not(unix))]
pub(super) fn seal_probe(_file: &std::path::Path) -> i32 {
    eprintln!("leleka seal-probe needs Linux");
    2
}

pub(super) fn print_report(report: &Report) {
    eprint!("{}", report.render());
}

pub(super) fn json_plan(ctx: &Context, steps: &[Step]) -> Value {
    json!({
        "mode": ctx.mode,
        "profile": ctx.config.as_ref().map(|c| c.profile.name.clone()),
        "preflight": ctx.report,
        "steps": steps,
        "engine_command": ctx.config.as_ref().map(|c| {
            let mut args = vec![ctx.paths.bin("leleka-inference").display().to_string()];
            args.extend(c.engine_args(c.kar_arg()));
            args
        }),
    })
}

pub(super) async fn preflight(opts: UpOptions) -> i32 {
    let ctx = gather(&opts, crate::env_settings::lookup);
    match (&ctx.profile, &ctx.report) {
        (Err(message), _) => {
            eprintln!("leleka: {message}");
            1
        }
        (Ok(_), Some(report)) => {
            if opts.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(report).expect("serializable")
                );
            } else {
                print_report(report);
            }
            i32::from(report.failed())
        }
        _ => 1,
    }
}
