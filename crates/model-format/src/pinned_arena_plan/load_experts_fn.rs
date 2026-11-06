//! Moved out of the parent module by STRA-338: fn load_experts, fn load_experts_ranges, fn read_up_to.

#[allow(unused_imports)]
use super::*;

/// `load_experts`: `layers` uniform ranges of `blobs_per_layer * blob_bytes`.
#[cfg(unix)]
pub fn load_experts(
    path: &std::path::Path,
    dst: &mut [u8],
    blob_bytes: u64,
    blobs_per_layer: u64,
    layers: u64,
    threads: usize,
    chunk: u64,
) -> LoadStats {
    let n = (blobs_per_layer * blob_bytes) as u64;
    let off: Vec<u64> = (0..layers).map(|l| l * blobs_per_layer * blob_bytes).collect();
    load_experts_ranges(path, dst, &off, &vec![n; layers as usize], threads, chunk)
}
/// `load_experts_ranges`: reads layer `L` (`layer_bytes[L]` bytes at file offset `layer_off[L]`) into `dst[layer_off[L]..]`
/// with `threads` workers, `chunk` bytes per read, and returns one FNV-1a per layer. A short read is an error, never a
/// zero fill.
#[cfg(unix)]
pub fn load_experts_ranges(
    path: &std::path::Path,
    dst: &mut [u8],
    layer_off: &[u64],
    layer_bytes: &[u64],
    threads: usize,
    chunk: u64,
) -> LoadStats {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;
    let mut st =
        LoadStats { ok: true, layers: layer_off.len() as u64, bytes: layer_bytes.iter().sum(), ..Default::default() };
    let threads = threads.max(1);
    let t0 = Instant::now();
    let fail = |mut st: LoadStats, message: String| {
        eprintln!("load_experts: {message}");
        st.seconds = -1.0;
        st.ok = false;
        st.error = message;
        st
    };
    if layer_off.len() != layer_bytes.len() || chunk == 0 {
        return fail(st, "layer offset and size lists differ, or the chunk is empty".into());
    }
    // carve disjoint destination windows (hardening: the Original trusts the ranges)
    let mut order: Vec<usize> = (0..layer_off.len()).collect();
    order.sort_by_key(|&l| layer_off[l]);
    let mut windows: Vec<Option<(u64, &mut [u8])>> = (0..layer_off.len()).map(|_| None).collect();
    let mut rest: &mut [u8] = dst;
    let mut cursor = 0u64;
    for &l in &order {
        let (o, n) = (layer_off[l], layer_bytes[l]);
        if o < cursor || o.checked_add(n).is_none_or(|e| e > cursor + rest.len() as u64) {
            return fail(st, format!("layer {l}: range {o}+{n} overlaps another layer or leaves the destination"));
        }
        let skip = (o - cursor) as usize;
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(skip);
        let (win, tail) = tail.split_at_mut(n as usize);
        windows[l] = Some((o, win));
        rest = tail;
        cursor = o + n;
    }
    let windows: Vec<Mutex<Option<(u64, &mut [u8])>>> = windows.into_iter().map(Mutex::new).collect();
    let next = AtomicUsize::new(0);
    let read_ns = AtomicU64::new(0);
    let copy_ns = AtomicU64::new(0);
    let error: Mutex<Option<String>> = Mutex::new(None);
    let hashes: Vec<AtomicU64> = (0..layer_off.len()).map(|_| AtomicU64::new(FNV_SEED)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let file = match std::fs::File::open(path) {
                    Ok(f) => f,
                    Err(_) => {
                        *error.lock().unwrap() = Some(format!("cannot open {}", path.display()));
                        return;
                    }
                };
                let mut buf = vec![0u8; chunk as usize];
                let (mut read_local, mut copy_local) = (0u64, 0u64);
                loop {
                    let l = next.fetch_add(1, Ordering::Relaxed);
                    if l >= windows.len() {
                        break;
                    }
                    let (off, window) = windows[l].lock().unwrap().take().expect("each layer is taken once");
                    let mut pos = 0usize;
                    let mut h = FNV_SEED;
                    while pos < window.len() {
                        let n = (window.len() - pos).min(chunk as usize);
                        let t_read = Instant::now();
                        let got = read_up_to(&file, &mut buf[..n], off + pos as u64);
                        read_local += t_read.elapsed().as_nanos() as u64;
                        if got != n {
                            *error.lock().unwrap() = Some(format!(
                                "short read in layer {l}: got {got} of {n} B at offset {}",
                                off + pos as u64
                            ));
                            return;
                        }
                        let t_copy = Instant::now();
                        window[pos..pos + n].copy_from_slice(&buf[..n]);
                        h = fnv1a64(&buf[..n], h);
                        copy_local += t_copy.elapsed().as_nanos() as u64;
                        pos += n;
                    }
                    hashes[l].store(h, Ordering::Relaxed);
                }
                read_ns.fetch_add(read_local, Ordering::Relaxed);
                copy_ns.fetch_add(copy_local, Ordering::Relaxed);
            });
        }
    });
    if let Some(message) = error.into_inner().unwrap() {
        return fail(st, message);
    }
    st.read_seconds = read_ns.load(Ordering::Relaxed) as f64 / 1e9;
    st.copy_seconds = copy_ns.load(Ordering::Relaxed) as f64 / 1e9;
    st.layer_checksums = hashes.iter().map(|h| h.load(Ordering::Relaxed)).collect();
    st.seconds = t0.elapsed().as_secs_f64();
    st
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
