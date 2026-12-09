//! STRA-338 size: the fill workers of `OriginalFileExpertSource::build_cache_complement`.

use super::{AtomicUsize, EXPERTS, Error, LAYERS, Mutex, NONE, Ordering, Result, abi, thread};

/// The first offset at or below `want` whose expert straddles `want`, else `want`.
pub(super) fn straddling_cut(layer_bytes: &[usize; LAYERS], offsets: &[usize], want: usize) -> usize {
    for (i, &off) in offsets.iter().enumerate() {
        if off != NONE && off < want && off.checked_add(layer_bytes[i / EXPERTS]).is_some_and(|end| end > want) {
            return off;
        }
    }
    want
}

/// One worker: claims layers until none are left or an earlier error was recorded.
fn fill_worker(per_layer: &[Vec<abi::Copy>], next: &AtomicUsize, first: &Mutex<Option<Error>>) {
    loop {
        let l = next.fetch_add(1, Ordering::Relaxed);
        if l >= per_layer.len() {
            break;
        }
        if first.lock().is_ok_and(|e| e.is_some()) {
            break;
        }
        run_layer(&per_layer[l], first);
    }
}

/// Runs one layer's copies in order; the first failure is recorded and ends the layer.
fn run_layer(jobs: &[abi::Copy], first: &Mutex<Option<Error>>) {
    for j in jobs {
        if let Err(e) = j.run() {
            record_first(first, e);
            break;
        }
    }
}

fn record_first(first: &Mutex<Option<Error>>, e: Error) {
    if let Ok(mut f) = first.lock() {
        if f.is_none() {
            *f = Some(e);
        }
    }
}

/// Six Original layer workers; one actor participates. No Context/Rc is sent.
pub(super) fn run_fill_workers(per_layer: &[Vec<abi::Copy>], stack: usize) -> Result<()> {
    let next = AtomicUsize::new(0);
    let first = Mutex::new(None);
    let work = || fill_worker(per_layer, &next, &first);
    thread::scope(|s| {
        let mut workers = Vec::new();
        workers.try_reserve_exact(5).map_err(|_| Error::HostAllocation)?;
        for _ in 0..5 {
            workers.push(
                thread::Builder::new().stack_size(stack).spawn_scoped(s, work).map_err(|_| Error::HostAllocation)?,
            );
        }
        work();
        for w in workers {
            if w.join().is_err() {
                return Err(Error::HostAllocation);
            }
        }
        Ok(())
    })?;
    if let Some(e) = first.into_inner().map_err(|_| Error::HostAllocation)? {
        return Err(e);
    }
    Ok(())
}
