//! The copy of the archive ranges into the memfd: a reader thread, and the progress loop of the caller.

use leleka_model_format::{
    bulk_read::{Plan, Report, Strategy, for_each_chunk},
    kar::Extent,
};
use std::{
    fs::File,
    os::unix::fs::FileExt,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

/// What the reader thread and the progress loop share.
struct CopyState {
    copied: AtomicU64,
    finished: AtomicBool,
    failure: Mutex<Option<String>>,
    report: Mutex<Option<Report>>,
}

/// Set on every exit, a panic included, so that the progress loop ends.
struct Finished<'a>(&'a AtomicBool);

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Copy `ranges` of `source` to the same offsets of `memory`, reporting (copied, wanted) about every 4 GiB. The
/// report of the
/// read (`None` when the reader did not leave one) once every wanted byte is in.
pub(super) fn copy_ranges(
    source: &File,
    memory: &File,
    ranges: &[Extent],
    mut progress: impl FnMut(u64, u64),
) -> Result<Option<Report>, String> {
    let want = ranges_len(ranges);
    // Large blocks on many threads (O_DIRECT where the file system allows it): the device sees a deep queue
    // instead of one 128 KiB readahead window at a time, and what is copied never enters the page cache, so the
    // memfd is the only copy of it in RAM (a sparse copy reads each of its extents the same way and nothing else).
    let plan = Plan::from_env();
    let state = CopyState {
        copied: AtomicU64::new(0),
        finished: AtomicBool::new(false),
        failure: Mutex::new(None),
        report: Mutex::new(None),
    };
    std::thread::scope(|scope| {
        scope.spawn(|| copy_worker(source, memory, ranges, plan, &state));
        report_progress(&state, want, &mut progress);
    });
    if let Some(message) = state.failure.into_inner().ok().flatten() {
        return Err(message);
    }
    if state.copied.load(Ordering::Relaxed) != want {
        return Err("the archive changed while it was being copied".into());
    }
    Ok(state.report.into_inner().ok().flatten())
}

/// The bytes the ranges add up to.
pub(super) fn ranges_len(ranges: &[Extent]) -> u64 {
    ranges.iter().map(|r| r.len).sum()
}

fn copy_worker(source: &File, memory: &File, ranges: &[Extent], plan: Plan, state: &CopyState) {
    let _finished = Finished(&state.finished);
    let mut strategy = None;
    let mut elapsed = std::time::Duration::ZERO;
    for range in ranges {
        match copy_range(source, memory, range, plan, &state.copied) {
            Ok(done) => {
                strategy = Some(done.strategy);
                elapsed += done.elapsed;
            }
            Err(e) => {
                if let Ok(mut f) = state.failure.lock() {
                    f.get_or_insert(format!("read failed: {e}"));
                }
                return;
            }
        }
    }
    // No extents at all is a valid (empty) sparse copy: nothing was read.
    let strategy = strategy.unwrap_or(Strategy::Plain);
    if let Ok(mut slot) = state.report.lock() {
        *slot = Some(Report {
            strategy,
            bytes: ranges_len(ranges),
            elapsed,
        });
    }
}

fn copy_range(
    source: &File,
    memory: &File,
    range: &Extent,
    plan: Plan,
    copied: &AtomicU64,
) -> std::io::Result<Report> {
    for_each_chunk(source, range.offset, range.len, plan, |offset, data| {
        memory.write_all_at(data, offset).map_err(|e| {
            std::io::Error::other(format!("write to memfd failed (out of memory?): {e}"))
        })?;
        copied.fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    })
}

fn report_progress(state: &CopyState, want: u64, progress: &mut impl FnMut(u64, u64)) {
    let mut reported = 0u64;
    while !state.finished.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let now = state.copied.load(Ordering::Relaxed);
        if now - reported >= 4 << 30 {
            reported = now;
            progress(now, want);
        }
    }
}
