//! Parallel expert load into a destination buffer: disjoint per-layer windows carved from the caller's ranges,
//! worker threads reading chunks by positional reads, and a per-layer FNV-1a checksum; a short read is an error.

use super::{ExpertLayout, FNV_SEED, LoadStats, ReadPlan, fnv1a64};

/// `load_experts`: `layers` uniform ranges of `blobs_per_layer * blob_bytes`.
#[cfg(unix)]
pub fn load_experts(path: &std::path::Path, dst: &mut [u8], layout: ExpertLayout, plan: ReadPlan) -> LoadStats {
    let ExpertLayout { blob_bytes, blobs_per_layer, layers } = layout;
    let n = (blobs_per_layer * blob_bytes) as u64;
    let off: Vec<u64> = (0..layers).map(|l| l * blobs_per_layer * blob_bytes).collect();
    load_experts_ranges(path, dst, &off, &vec![n; layers as usize], plan)
}
/// `load_experts_ranges`: reads layer `L` (`layer_bytes[L]` bytes at file offset `layer_off[L]`) into
/// `dst[layer_off[L]..]`
/// with `threads` workers, `chunk` bytes per read, and returns one FNV-1a per layer. A short read is an error, never a
/// zero fill.
#[cfg(unix)]
pub fn load_experts_ranges(
    path: &std::path::Path,
    dst: &mut [u8],
    layer_off: &[u64],
    layer_bytes: &[u64],
    plan: ReadPlan,
) -> LoadStats {
    let ReadPlan { threads, chunk_bytes: chunk } = plan;
    let mut st =
        LoadStats { ok: true, layers: layer_off.len() as u64, bytes: layer_bytes.iter().sum(), ..Default::default() };
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    let t0 = std::time::Instant::now();
    if layer_off.len() != layer_bytes.len() || chunk == 0 {
        return load_failure(st, "layer offset and size lists differ, or the chunk is empty".into());
    }
    let windows = match carve_windows(dst, layer_off, layer_bytes) {
        Ok(windows) => windows,
        Err(message) => return load_failure(st, message),
    };
    match run_workers(path, windows, threads.max(1), chunk) {
        Ok(done) => {
            done.fill(&mut st);
            st.seconds = t0.elapsed().as_secs_f64();
            st
        }
        Err(message) => load_failure(st, message),
    }
}

#[cfg(unix)]
fn load_failure(mut st: LoadStats, message: String) -> LoadStats {
    eprintln!("load_experts: {message}");
    st.seconds = -1.0;
    st.ok = false;
    st.error = message;
    st
}

/// The destination window of every layer: (file offset, disjoint slice of `dst`).
#[cfg(unix)]
type LayerWindows<'a> = Vec<std::sync::Mutex<Option<(u64, &'a mut [u8])>>>;

/// Carves disjoint destination windows (hardening: the Original trusts the ranges).
#[cfg(unix)]
fn carve_windows<'a>(dst: &'a mut [u8], layer_off: &[u64], layer_bytes: &[u64]) -> Result<LayerWindows<'a>, String> {
    let mut order: Vec<usize> = (0..layer_off.len()).collect();
    order.sort_by_key(|&l| layer_off[l]);
    let mut windows: Vec<Option<(u64, &mut [u8])>> = (0..layer_off.len()).map(|_| None).collect();
    let mut rest: &mut [u8] = dst;
    let mut cursor = 0u64;
    for &l in &order {
        let (o, n) = (layer_off[l], layer_bytes[l]);
        if o < cursor || o.checked_add(n).is_none_or(|e| e > cursor + rest.len() as u64) {
            return Err(format!("layer {l}: range {o}+{n} overlaps another layer or leaves the destination"));
        }
        let skip = (o - cursor) as usize;
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(skip);
        let (win, tail) = tail.split_at_mut(n as usize);
        windows[l] = Some((o, win));
        rest = tail;
        cursor = o + n;
    }
    Ok(windows.into_iter().map(std::sync::Mutex::new).collect())
}

/// What the load workers share: the layers still to take, their timers, the first error and the layer hashes.
#[cfg(unix)]
struct LoadShared<'a> {
    windows: LayerWindows<'a>,
    next: std::sync::atomic::AtomicUsize,
    read_ns: std::sync::atomic::AtomicU64,
    copy_ns: std::sync::atomic::AtomicU64,
    error: std::sync::Mutex<Option<String>>,
    hashes: Vec<std::sync::atomic::AtomicU64>,
}

/// Read and copy time of the layers one worker finished, in nanoseconds.
#[cfg(unix)]
#[derive(Default)]
struct WorkerTimers {
    read: u64,
    copy: u64,
}

#[cfg(unix)]
impl LoadShared<'_> {
    fn fill(&self, st: &mut LoadStats) {
        use std::sync::atomic::Ordering;
        st.read_seconds = self.read_ns.load(Ordering::Relaxed) as f64 / 1e9;
        st.copy_seconds = self.copy_ns.load(Ordering::Relaxed) as f64 / 1e9;
        st.layer_checksums = self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).collect();
    }
}

/// Runs `threads` workers over the layers; the first error any of them reports fails the load.
#[cfg(unix)]
fn run_workers<'a>(
    path: &std::path::Path,
    windows: LayerWindows<'a>,
    threads: usize,
    chunk: u64,
) -> Result<LoadShared<'a>, String> {
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    let hashes = (0..windows.len()).map(|_| AtomicU64::new(FNV_SEED)).collect();
    let mut shared = LoadShared {
        windows,
        next: AtomicUsize::new(0),
        read_ns: AtomicU64::new(0),
        copy_ns: AtomicU64::new(0),
        error: std::sync::Mutex::new(None),
        hashes,
    };
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| load_worker(&shared, path, chunk));
        }
    });
    match shared.error.get_mut().unwrap().take() {
        Some(message) => Err(message),
        None => Ok(shared),
    }
}

#[cfg(unix)]
fn load_worker(shared: &LoadShared<'_>, path: &std::path::Path, chunk: u64) {
    use std::sync::atomic::Ordering;
    let Ok(file) = std::fs::File::open(path) else {
        *shared.error.lock().unwrap() = Some(format!("cannot open {}", path.display()));
        return;
    };
    let mut buf = vec![0u8; chunk as usize];
    let mut timers = WorkerTimers::default();
    loop {
        let l = shared.next.fetch_add(1, Ordering::Relaxed);
        if l >= shared.windows.len() {
            break;
        }
        let (off, window) = shared.windows[l].lock().unwrap().take().expect("each layer is taken once");
        match read_layer(&file, &mut buf, (l, off), window, &mut timers) {
            Ok(hash) => shared.hashes[l].store(hash, Ordering::Relaxed),
            Err(message) => {
                *shared.error.lock().unwrap() = Some(message);
                return;
            }
        }
    }
    shared.read_ns.fetch_add(timers.read, Ordering::Relaxed);
    shared.copy_ns.fetch_add(timers.copy, Ordering::Relaxed);
}

/// Reads one layer chunk by chunk into its window; returns the FNV-1a of the layer. A short read is an error.
#[cfg(unix)]
fn read_layer(
    file: &std::fs::File,
    buf: &mut [u8],
    (l, off): (usize, u64),
    window: &mut [u8],
    timers: &mut WorkerTimers,
) -> Result<u64, String> {
    use std::time::Instant;
    let mut pos = 0usize;
    let mut h = FNV_SEED;
    while pos < window.len() {
        let n = (window.len() - pos).min(buf.len());
        let t_read = Instant::now();
        let got = read_up_to(file, &mut buf[..n], off + pos as u64);
        timers.read += t_read.elapsed().as_nanos() as u64;
        if got != n {
            return Err(format!("short read in layer {l}: got {got} of {n} B at offset {}", off + pos as u64));
        }
        let t_copy = Instant::now();
        window[pos..pos + n].copy_from_slice(&buf[..n]);
        h = fnv1a64(&buf[..n], h);
        timers.copy += t_copy.elapsed().as_nanos() as u64;
        pos += n;
    }
    Ok(h)
}
#[cfg(unix)]
pub(super) fn read_up_to(file: &std::fs::File, buf: &mut [u8], offset: u64) -> usize {
    use std::os::unix::fs::FileExt;
    let mut got = 0;
    while got < buf.len() {
        match file.read_at(&mut buf[got..], offset + got as u64) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    got
}
