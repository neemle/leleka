//! Host-only half of the Original `src/core/pinned.cu` ("the pinned host arena and the parallel expert load"): the
//! shared-file arena header and its admission rules, the page-lock registration plan (whole arena, capped, or sliced
//! registration with its `STRATA_ARENA_PIN_GIB` cap), `fnv1a64`, and the parallel `load_experts_ranges` reader with its
//! per-layer checksums. The OS/CUDA calls (`mmap`, `VirtualAlloc`, `cudaHostRegister`, `mlock`) are the driver's: they
//! are expressed here as callbacks/outcomes so the control flow, notes and error texts are testable on any host.
//!
//! Deviations from the Original, all hardening: layer ranges must lie inside `dst` and must not overlap (the Original
//! trusts the caller); reads use positional I/O (`read_exact_at`) instead of one `FILE*` per thread, which has the same
//! effect (no shared seek position) and reaches the disk with the requested chunk size.

use std::fmt::Write as _;

/// Seed constant exactly as written in pinned.cu (`1469598103934665603`, one digit short of the textbook FNV offset).
pub const FNV_SEED: u64 = 1_469_598_103_934_665_603;
const FNV_PRIME: u64 = 1_099_511_628_211;
pub fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |h, b| (h ^ u64::from(*b)).wrapping_mul(FNV_PRIME))
}

// -------------------------------------------------------------------------------- shared arena file

pub const SHARED_ARENA_HEADER_BYTES: u64 = 4096;
pub const SHARED_ARENA_MAGIC: [u8; 16] = *b"STRATA-ARENA-V1\0";

/// `SharedArenaHeader` (72 bytes, host byte order = little endian on every supported target):
/// `char magic[16]; u32 version; u32 header_bytes; u64 arena_bytes; u64 pack_hash; u64 reserved[4]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedArenaHeader {
    pub magic: [u8; 16],
    pub version: u32,
    pub header_bytes: u32,
    pub arena_bytes: u64,
    pub pack_hash: u64,
}
pub const SHARED_ARENA_HEADER_STRUCT_BYTES: usize = 72;
impl SharedArenaHeader {
    pub fn new(arena_bytes: u64, pack_hash: u64) -> Self {
        Self { magic: SHARED_ARENA_MAGIC, version: 1, header_bytes: SHARED_ARENA_HEADER_BYTES as u32, arena_bytes, pack_hash }
    }
    pub fn encode(&self) -> [u8; SHARED_ARENA_HEADER_STRUCT_BYTES] {
        let mut out = [0u8; SHARED_ARENA_HEADER_STRUCT_BYTES];
        out[0..16].copy_from_slice(&self.magic);
        out[16..20].copy_from_slice(&self.version.to_le_bytes());
        out[20..24].copy_from_slice(&self.header_bytes.to_le_bytes());
        out[24..32].copy_from_slice(&self.arena_bytes.to_le_bytes());
        out[32..40].copy_from_slice(&self.pack_hash.to_le_bytes());
        out
    }
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SHARED_ARENA_HEADER_STRUCT_BYTES {
            return None;
        }
        Some(Self {
            magic: bytes[0..16].try_into().ok()?,
            version: u32::from_le_bytes(bytes[16..20].try_into().ok()?),
            header_bytes: u32::from_le_bytes(bytes[20..24].try_into().ok()?),
            arena_bytes: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            pack_hash: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
        })
    }
}

/// What `reserve()` does with the shared file for the current open state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SharedFileAction {
    /// Size 0: `ftruncate(file_bytes)` then `pwrite` this header at offset 0, then map.
    Create { file_bytes: u64, header: SharedArenaHeader },
    /// Existing file with a matching header: map it.
    Reuse { file_bytes: u64 },
}
pub const SHARED_NOTE_MAPPED: &str = "pack hash checked";
/// The admission order of `reserve`: nonzero hash, header-size overflow, then fresh/existing-file checks. `existing` is
/// `None` for a file that does not exist yet, else its `(st_size, first header bytes)`.
pub fn plan_shared_file(path: &str, bytes: u64, pack_hash: u64, existing: Option<(u64, &[u8])>) -> Result<SharedFileAction, String> {
    if pack_hash == 0 {
        return Err("shared arena requires a nonzero pack hash".into());
    }
    let file_bytes = SHARED_ARENA_HEADER_BYTES.checked_add(bytes).ok_or("shared arena size overflows its header")?;
    let fresh = existing.is_none_or(|(size, _)| size == 0);
    if fresh {
        return Ok(SharedFileAction::Create { file_bytes, header: SharedArenaHeader::new(bytes, pack_hash) });
    }
    let (size, head) = existing.expect("non-fresh has a state");
    if size != file_bytes {
        return Err(format!("shared arena {path} is {size} B, expected {file_bytes} B including its header"));
    }
    let header = SharedArenaHeader::decode(head);
    match header {
        Some(h) if h.magic == SHARED_ARENA_MAGIC && h.version == 1 && u64::from(h.header_bytes) == SHARED_ARENA_HEADER_BYTES && h.arena_bytes == bytes => {
            if h.pack_hash != pack_hash {
                return Err(format!("shared arena {path} was written for pack hash {:016x}, expected {:016x}", h.pack_hash, pack_hash));
            }
            Ok(SharedFileAction::Reuse { file_bytes })
        }
        _ => Err(format!("shared arena {path} has an incompatible or missing header")),
    }
}
/// The arena note of a successful shared mapping: `MAP_SHARED file <path> (pack hash checked)`.
pub fn shared_mapping_note(path: &str) -> String {
    format!("MAP_SHARED file {path} ({SHARED_NOTE_MAPPED})")
}

/// Open or create the shared arena file and run [`plan_shared_file`] over its real state; creating writes the header.
/// Returns the open file (the caller maps `file_bytes` from offset 0, the arena starts `SHARED_ARENA_HEADER_BYTES` in).
#[cfg(unix)]
pub fn open_shared_arena_file(path: &std::path::Path, bytes: u64, pack_hash: u64) -> Result<(std::fs::File, SharedFileAction), String> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    let shown = path.display().to_string();
    if pack_hash == 0 {
        return Err("shared arena requires a nonzero pack hash".into());
    }
    if bytes > u64::MAX - SHARED_ARENA_HEADER_BYTES {
        return Err("shared arena size overflows its header".into());
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("cannot open shared arena {shown}: {e}"))?;
    let size = file.metadata().map_err(|e| format!("cannot stat shared arena {shown}: {e}"))?.len();
    let mut head = [0u8; SHARED_ARENA_HEADER_STRUCT_BYTES];
    let have_head = if size == 0 {
        false
    } else {
        file.read_exact_at(&mut head, 0).is_ok()
    };
    let plan = plan_shared_file(&shown, bytes, pack_hash, Some((size, if have_head { &head[..] } else { &[] })))?;
    if let SharedFileAction::Create { file_bytes, header } = &plan {
        file.set_len(*file_bytes).map_err(|e| format!("cannot size shared arena {shown}: {e}"))?;
        file.write_all_at(&header.encode(), 0).map_err(|e| format!("cannot write shared arena header {shown}: {e}"))?;
    }
    Ok((file, plan))
}

// -------------------------------------------------------------------------------- registration plan

/// `STRATA_ARENA_PIN_GIB`: -1 unset/invalid (the engine decides), 0 no cap, N > 0 GiB, -2 "auto".
pub fn arena_pin_cap_gib(value: Option<&str>) -> i32 {
    match value {
        None | Some("") => -1,
        Some("auto") => -2,
        Some(v) => {
            let n = atoi(v);
            if n < 0 { -1 } else { n }
        }
    }
}
fn atoi(s: &str) -> i32 {
    let t = s.trim_start();
    let (neg, t) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let mut n: i64 = 0;
    for c in t.bytes().take_while(u8::is_ascii_digit) {
        n = (n * 10 + i64::from(c - b'0')).min(i64::from(i32::MAX));
    }
    (if neg { -n } else { n }) as i32
}
/// `uniform_bounds(bytes, slice)`: slice start offsets followed by the end of the last slice; empty for `slice == 0`.
pub fn uniform_bounds(bytes: u64, slice: u64) -> Vec<u64> {
    let mut b = Vec::new();
    if slice == 0 {
        return b;
    }
    let mut off = 0;
    while off + slice <= bytes {
        b.push(off);
        off += slice;
    }
    if let Some(&last) = b.last() {
        b.push(last + slice);
    }
    b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinMode {
    /// One `cudaHostRegister` over the whole arena.
    Whole,
    /// Registration capped from the start (`capped`): sliced registration within `cap` bytes.
    Capped { cap: u64 },
    /// The whole range was refused by the driver: sliced registration to the driver's refusal.
    SlicedAfterRefusal,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinDecision {
    pub cap: u64,
    pub cap_why: &'static str,
    pub capped: bool,
}
/// The start of the registration branch: `max_pinned_bytes` from the caller wins, else `STRATA_ARENA_PIN_GIB=N`;
/// capped only when `cap > 0 && cap < bytes && bounds.len() >= 2`.
pub fn decide_pin(bytes: u64, bounds_len: usize, max_pinned_bytes: u64, env_gib: i32) -> PinDecision {
    let mut cap = max_pinned_bytes;
    let mut cap_why = "by the engine (multi-GPU under WDDM, or remote experts)";
    if cap == 0 && env_gib > 0 {
        cap = (env_gib as u64) << 30;
        cap_why = "by STRATA_ARENA_PIN_GIB";
    }
    PinDecision { cap, cap_why, capped: cap > 0 && cap < bytes && bounds_len >= 2 }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlicedPin {
    pub slice_starts: Vec<u64>,
    pub registered_bytes: u64,
    pub registered_slices: u32,
}
/// The slice loop: register `[bounds[i], bounds[i+1])` in order until the limit (`limited`: `off > limit || n > limit -
/// off` stops) or the first refusal. `register(offset, length)` is `cudaHostRegister(base + offset, length)`.
pub fn pin_sliced(bounds: &[u64], limit: Option<u64>, mut register: impl FnMut(u64, u64) -> bool) -> SlicedPin {
    let mut out = SlicedPin::default();
    for w in bounds.windows(2) {
        let (off, n) = (w[0], w[1] - w[0]);
        if limit.is_some_and(|limit| off > limit || n > limit - off) {
            break;
        }
        if !register(off, n) {
            break;
        }
        out.slice_starts.push(off);
        out.registered_bytes = off + n;
        out.registered_slices += 1;
    }
    out
}
/// The note the constructor builds after a sliced registration (`snprintf("%.1f")` of the limit in GiB included).
pub fn sliced_note(decision: &PinDecision, refusal: &str, limited: bool, limit: u64, limit_why: &str, pinned: &SlicedPin, previous_note: &str) -> String {
    let mut note = String::new();
    if decision.capped {
        let _ = write!(note, "cudaHostRegister limited to {} GiB {}; ", decision.cap >> 30, decision.cap_why);
    } else {
        let _ = write!(note, "cudaHostRegister of the whole arena FAILED ({refusal}); ");
        if limited {
            let _ = write!(
                note,
                "slices capped at {:.1} GiB ({limit_why}; STRATA_ARENA_PIN_GIB=auto; N sets a cap; #243); ",
                limit as f64 / (1u64 << 30) as f64
            );
        }
    }
    let _ = write!(note, "{} slices pinned ({} GiB); {previous_note}", pinned.registered_slices, pinned.registered_bytes >> 30);
    note
}
/// Whether `STRATA_ARENA_LOCK=0` disables the working-set lock of the unpinned remainder.
pub fn arena_lock_enabled(value: Option<&str>) -> bool {
    value != Some("0")
}

// -------------------------------------------------------------------------------- parallel expert load

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub seconds: f64,
    pub read_seconds: f64,
    pub copy_seconds: f64,
    pub ok: bool,
    pub error: String,
    pub bytes: u64,
    pub layers: u64,
    pub layer_checksums: Vec<u64>,
}
impl LoadStats {
    pub fn gib_per_second(&self) -> f64 {
        if self.seconds > 0.0 { self.bytes as f64 / (1024.0 * 1024.0 * 1024.0) / self.seconds } else { 0.0 }
    }
    pub fn read_gib_per_second(&self, threads: usize) -> f64 {
        if self.read_seconds <= 0.0 || threads < 1 {
            return 0.0;
        }
        self.bytes as f64 / (1024.0 * 1024.0 * 1024.0) / (self.read_seconds / threads as f64)
    }
}

/// `load_experts`: `layers` uniform ranges of `blobs_per_layer * blob_bytes`.
#[cfg(unix)]
pub fn load_experts(path: &std::path::Path, dst: &mut [u8], blob_bytes: u64, blobs_per_layer: u64, layers: u64, threads: usize, chunk: u64) -> LoadStats {
    let n = (blobs_per_layer * blob_bytes) as u64;
    let off: Vec<u64> = (0..layers).map(|l| l * blobs_per_layer * blob_bytes).collect();
    load_experts_ranges(path, dst, &off, &vec![n; layers as usize], threads, chunk)
}
/// `load_experts_ranges`: reads layer `L` (`layer_bytes[L]` bytes at file offset `layer_off[L]`) into `dst[layer_off[L]..]`
/// with `threads` workers, `chunk` bytes per read, and returns one FNV-1a per layer. A short read is an error, never a
/// zero fill.
#[cfg(unix)]
pub fn load_experts_ranges(path: &std::path::Path, dst: &mut [u8], layer_off: &[u64], layer_bytes: &[u64], threads: usize, chunk: u64) -> LoadStats {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;
    let mut st = LoadStats { ok: true, layers: layer_off.len() as u64, bytes: layer_bytes.iter().sum(), ..Default::default() };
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
                            *error.lock().unwrap() = Some(format!("short read in layer {l}: got {got} of {n} B at offset {}", off + pos as u64));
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
fn read_up_to(file: &std::fs::File, buf: &mut [u8], offset: u64) -> usize {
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

#[cfg(test)]
mod tests;
