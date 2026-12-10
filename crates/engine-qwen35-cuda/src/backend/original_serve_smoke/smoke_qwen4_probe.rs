//! The logits probe of the Qwen4-35B smoke: every verifier window hands its logits rows here, and each row's best
//! candidates are printed (`LOGITS req=.. pos=.. top=[(id, value) ..]`); with `LELEKA_Q4_LOGITS_DIR` the whole row
//! is also written as little-endian f32 to `<dir>/r<request>-p<position>-<n>.f32`. A request counter set by the smoke
//! tells the rows of one request from those of the next.
//!
//! * `LELEKA_Q4_LOGITS_TOP`   how many candidates a line prints (default 8, 0 turns the probe off).
use std::sync::atomic::{AtomicUsize, Ordering};

/// The number of the request the smoke is running.
static REQUEST: AtomicUsize = AtomicUsize::new(0);
/// Rows seen, to keep two rows of one position (a retried window) apart in the file names.
static ROWS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn set_request(number: usize) {
    REQUEST.store(number, Ordering::Relaxed);
}

/// The `count` largest values of `logits` with their ids, largest first.
fn top(logits: &[f32], count: usize) -> Vec<(usize, f32)> {
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(count + 1);
    for (id, &value) in logits.iter().enumerate() {
        if best.len() == count && best.last().is_some_and(|&(_, last)| value <= last) {
            continue;
        }
        let at = best.iter().position(|&(_, other)| value > other).unwrap_or(best.len());
        best.insert(at, (id, value));
        best.truncate(count);
    }
    best
}

fn probe(position: u64, row: usize, logits: &[f32]) {
    let request = REQUEST.load(Ordering::Relaxed);
    let count = std::env::var("LELEKA_Q4_LOGITS_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    if count == 0 {
        return;
    }
    let (mut sum, mut square) = (0.0f64, 0.0f64);
    for &value in logits {
        sum += f64::from(value);
        square += f64::from(value) * f64::from(value);
    }
    let n = logits.len() as f64;
    let best = top(logits, count);
    eprintln!(
        "LOGITS req={request} pos={position} row={row} mean={:.4} rms={:.4} top={:?}",
        sum / n,
        (square / n).sqrt(),
        best
    );
    if let Some(directory) = std::env::var_os("LELEKA_Q4_LOGITS_DIR") {
        let number = ROWS.fetch_add(1, Ordering::Relaxed);
        let path = std::path::Path::new(&directory).join(format!("r{request}-p{position}-{number}.f32"));
        let bytes: Vec<u8> = logits.iter().flat_map(|value| value.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    }
}

/// Install the probe in this process (harmless to repeat).
pub(super) fn install() {
    leleka_cuda_driver::install_logits_probe(probe);
}
