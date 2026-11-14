//! FNV-1a hash, the shared arena file header and its create-or-reuse admission, the pin-registration plan (env
//! cap, uniform slices, sliced registration notes, lock switch) and LoadStats throughput accessors.

use std::fmt::Write as _;
use super::{
    FNV_PRIME, LoadStats, PinDecision, SHARED_ARENA_HEADER_BYTES, SHARED_ARENA_HEADER_STRUCT_BYTES, SHARED_ARENA_MAGIC,
    SHARED_NOTE_MAPPED, SharedArenaHeader, SharedFileAction, SliceLimit, SlicedPin,
};

pub fn fnv1a64(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |h, b| (h ^ u64::from(*b)).wrapping_mul(FNV_PRIME))
}
impl SharedArenaHeader {
    pub fn new(arena_bytes: u64, pack_hash: u64) -> Self {
        Self {
            magic: SHARED_ARENA_MAGIC,
            version: 1,
            header_bytes: SHARED_ARENA_HEADER_BYTES as u32,
            arena_bytes,
            pack_hash,
        }
    }
    /// The header of a version-1 arena of `bytes` bytes (the pack hash is compared separately).
    fn describes(&self, bytes: u64) -> bool {
        self.magic == SHARED_ARENA_MAGIC
            && self.version == 1
            && u64::from(self.header_bytes) == SHARED_ARENA_HEADER_BYTES
            && self.arena_bytes == bytes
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
/// The admission order of `reserve`: nonzero hash, header-size overflow, then fresh/existing-file checks. `existing` is
/// `None` for a file that does not exist yet, else its `(st_size, first header bytes)`.
pub fn plan_shared_file(
    path: &str,
    bytes: u64,
    pack_hash: u64,
    existing: Option<(u64, &[u8])>,
) -> Result<SharedFileAction, String> {
    if pack_hash == 0 {
        return Err("shared arena requires a nonzero pack hash".into());
    }
    let file_bytes = SHARED_ARENA_HEADER_BYTES.checked_add(bytes).ok_or("shared arena size overflows its header")?;
    match existing {
        Some((size, head)) if size != 0 => check_existing_shared_file(path, (bytes, pack_hash, file_bytes), size, head),
        _ => Ok(SharedFileAction::Create { file_bytes, header: SharedArenaHeader::new(bytes, pack_hash) }),
    }
}

/// A shared arena file that already has content is reused only when its size and header are exactly the expected ones.
fn check_existing_shared_file(
    path: &str,
    (bytes, pack_hash, file_bytes): (u64, u64, u64),
    size: u64,
    head: &[u8],
) -> Result<SharedFileAction, String> {
    if size != file_bytes {
        return Err(format!("shared arena {path} is {size} B, expected {file_bytes} B including its header"));
    }
    match SharedArenaHeader::decode(head) {
        Some(h) if h.describes(bytes) => {
            if h.pack_hash != pack_hash {
                return Err(format!(
                    "shared arena {path} was written for pack hash {:016x}, expected {:016x}",
                    h.pack_hash, pack_hash
                ));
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
pub fn open_shared_arena_file(
    path: &std::path::Path,
    bytes: u64,
    pack_hash: u64,
) -> Result<(std::fs::File, SharedFileAction), String> {
    use std::os::unix::fs::FileExt;
    let shown = path.display().to_string();
    check_arena_request(bytes, pack_hash)?;
    let file = open_arena_file(path, &shown)?;
    let size = file.metadata().map_err(|e| format!("cannot stat shared arena {shown}: {e}"))?.len();
    let mut head = [0u8; SHARED_ARENA_HEADER_STRUCT_BYTES];
    let have_head = size != 0 && file.read_exact_at(&mut head, 0).is_ok();
    let plan = plan_shared_file(&shown, bytes, pack_hash, Some((size, if have_head { &head[..] } else { &[] })))?;
    if let SharedFileAction::Create { file_bytes, header } = &plan {
        file.set_len(*file_bytes).map_err(|e| format!("cannot size shared arena {shown}: {e}"))?;
        file.write_all_at(&header.encode(), 0).map_err(|e| format!("cannot write shared arena header {shown}: {e}"))?;
    }
    Ok((file, plan))
}

/// The pack hash is nonzero and the arena plus its header fits in 64 bits.
#[cfg(unix)]
fn check_arena_request(bytes: u64, pack_hash: u64) -> Result<(), String> {
    if pack_hash == 0 {
        return Err("shared arena requires a nonzero pack hash".into());
    }
    if bytes > u64::MAX - SHARED_ARENA_HEADER_BYTES {
        return Err("shared arena size overflows its header".into());
    }
    Ok(())
}

#[cfg(unix)]
fn open_arena_file(path: &std::path::Path, shown: &str) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("cannot open shared arena {shown}: {e}"))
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
pub(super) fn atoi(s: &str) -> i32 {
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
pub fn sliced_note(
    decision: &PinDecision,
    refusal: &str,
    slice_limit: SliceLimit<'_>,
    pinned: &SlicedPin,
    previous_note: &str,
) -> String {
    let SliceLimit { is_limited, limit, why: limit_why } = slice_limit;
    let mut note = String::new();
    if decision.capped {
        let _ = write!(note, "cudaHostRegister limited to {} GiB {}; ", decision.cap >> 30, decision.cap_why);
    } else {
        let _ = write!(note, "cudaHostRegister of the whole arena FAILED ({refusal}); ");
        if is_limited {
            let _ = write!(
                note,
                "slices capped at {:.1} GiB ({limit_why}; STRATA_ARENA_PIN_GIB=auto; N sets a cap; #243); ",
                limit as f64 / (1u64 << 30) as f64
            );
        }
    }
    let _ = write!(
        note,
        "{} slices pinned ({} GiB); {previous_note}",
        pinned.registered_slices,
        pinned.registered_bytes >> 30
    );
    note
}
/// Whether `STRATA_ARENA_LOCK=0` disables the working-set lock of the unpinned remainder.
pub fn arena_lock_enabled(value: Option<&str>) -> bool {
    value != Some("0")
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
