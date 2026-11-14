//! Run-time policy of the per-architecture PTX layer: the stream-K on/off switch (env vars and marker files), the
//! forced SM count and chunk-drain diagnostics, the compute-capability gates, and the sm_86 companion image lookup.

use super::STREAM_K_AVOIDED;
#[cfg(feature = "sm86")]
use super::imp;

/// STRA-235: the grouped / MTP / resident MMQ launch one block per tile instead of the stream-K grid of `sms` blocks
/// (no split of the K loop, no fixup kernel). On by default for an sm_86-class device (latched by
/// `latch_stream_k_policy`, called where the owners of those kernels are built with the device's context current);
/// `LELEKA_MMQ_STREAMK=1` restores the stream-K grid there; `LELEKA_MMQ_NO_STREAMK=1` forces it everywhere, and so
/// does the existence of the file named by `LELEKA_MMQ_NO_STREAMK_FILE` (looked at most every 250 ms, so an A/B can
/// switch arms inside one engine). On a native sm_120 device with none of these set it is false and every grid is
/// exactly the one of the sealed code.
pub(crate) fn stream_k_off() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static PATHS: std::sync::OnceLock<[Option<std::path::PathBuf>; 2]> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| crate::settings::var_os("LELEKA_MMQ_NO_STREAMK").is_some_and(|v| v != "0"));
    let paths = PATHS.get_or_init(|| {
        ["LELEKA_MMQ_NO_STREAMK_FILE", "LELEKA_MMQ_STREAMK_FILE"]
            .map(|name| crate::settings::var_os(name).map(std::path::PathBuf::from))
    });
    if paths.iter().any(Option::is_some) {
        let [no_streamk, streamk] = marker_files_present(paths);
        // the file of `LELEKA_MMQ_STREAMK_FILE` forces the stream-K grid back on (an A/B control inside one engine)
        if streamk {
            return false;
        }
        if no_streamk {
            return true;
        }
    }
    fixed || STREAM_K_AVOIDED.load(Relaxed)
}

/// Presence of the two marker files (`LELEKA_MMQ_NO_STREAMK_FILE`, `LELEKA_MMQ_STREAMK_FILE`), looked at most every
/// 250 ms.
fn marker_files_present(paths: &[Option<std::path::PathBuf>; 2]) -> [bool; 2] {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static CHECKED: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    static PRESENT: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    let now = CHECKED.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_MS.load(Relaxed);
    if last == u64::MAX || now.saturating_sub(last) >= 250 {
        LAST_MS.store(now, Relaxed);
        for (path, present) in paths.iter().zip(&PRESENT) {
            present.store(path.as_ref().is_some_and(|p| p.exists()), Relaxed);
        }
    }
    [PRESENT[0].load(Relaxed), PRESENT[1].load(Relaxed)]
}

/// EXPERIMENTAL diagnostic (STRA-235): `LELEKA_FORCE_SMS=N` makes the MMQ and MTP-prefill owners plan their stream-K
/// grids (and size their fixup workspaces) for N SMs instead of the device's count, e.g. 48 on a 5090 to run the
/// laptop's decomposition there.
pub(crate) fn forced_sms(real: u32) -> u32 {
    crate::settings::var("LELEKA_FORCE_SMS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|n| (1..=4096).contains(n))
        .unwrap_or(real)
}

/// EXPERIMENTAL diagnostic (STRA-235): `LELEKA_CHUNK_DRAIN=1`, or the existence of the file named by
/// `LELEKA_CHUNK_DRAIN_FILE` (looked at most every 250 ms), drains the whole context before the expert cache lends
/// its tail to a prompt chunk and again when the chunk's arena is released: nothing of one chunk (or of the refill /
/// decode before it) can overlap the next.
pub(crate) fn chunk_drain() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    static PRESENT: AtomicBool = AtomicBool::new(false);
    if *FIXED.get_or_init(|| crate::settings::var_os("LELEKA_CHUNK_DRAIN").is_some_and(|v| v != "0")) {
        return true;
    }
    let Some(path) =
        PATH.get_or_init(|| crate::settings::var_os("LELEKA_CHUNK_DRAIN_FILE").map(std::path::PathBuf::from)).as_ref()
    else {
        return false;
    };
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_MS.load(Relaxed);
    if last == u64::MAX || now.saturating_sub(last) >= 250 {
        LAST_MS.store(now, Relaxed);
        PRESENT.store(path.exists(), Relaxed);
    }
    PRESENT.load(Relaxed)
}

/// Decide the default of [`stream_k_off`] for the device that is current on this thread (needs a current context).
pub(crate) fn latch_stream_k_policy() {
    if crate::settings::var_os("LELEKA_MMQ_STREAMK").is_some_and(|v| v != "0") {
        return;
    }
    #[cfg(feature = "sm86")]
    if !native_sm120() {
        STREAM_K_AVOIDED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Accept the compute-capability major of the scalar-MTP and prefill modules (sm_120 sealed, or an sm_86-class
/// device when the companions are built in).
#[inline]
pub(crate) fn cc_major_ok(major: i32) -> bool {
    major == 12 || (cfg!(feature = "sm86") && (8..12).contains(&major))
}

/// Accept the (major, minor) of the MMQ resident modules (sm_120 exactly, or >= 8.6 below 12.0 with `sm86`).
#[inline]
pub(crate) fn mmq_cc_ok(major: i32, minor: i32) -> bool {
    (major, minor) == (12, 0) || (cfg!(feature = "sm86") && companion_cc(major, minor))
}

/// Devices the sm_86 companions are valid for: PTX built for sm_86 loads on every device with cc >= 8.6, and the
/// sealed sm_120 image keeps the cc 12.x devices.
#[inline]
pub(crate) fn companion_cc(major: i32, minor: i32) -> bool {
    (major, minor) >= (8, 6) && major < 12
}

/// The sealed image can be loaded by the current device: always without `sm86`; with it, on a cc < 12 device only if a
/// pinned companion exists. Needs a current context.
#[cfg(feature = "sm86")]
pub(crate) fn loadable(ptx: &[u8]) -> bool {
    match imp::current_cc() {
        Some((major, minor)) if companion_cc(major, minor) => companion_for(ptx).is_some(),
        Some(_) => true,
        None => false,
    }
}

/// The current device runs the sealed sm_120 images natively (cc >= 12). Needs a current context.
#[cfg(feature = "sm86")]
pub(crate) fn native_sm120() -> bool {
    matches!(imp::current_cc(), Some((major, _)) if major >= 12)
}

#[cfg(not(feature = "sm86"))]
#[inline]
pub(crate) fn image(ptx: &[u8]) -> &[u8] {
    ptx
}

#[cfg(feature = "sm86")]
pub(crate) fn image(ptx: &[u8]) -> &[u8] {
    match imp::current_cc() {
        Some((major, minor)) if companion_cc(major, minor) => companion_for(ptx).unwrap_or_else(|| {
            trace_passed_through(ptx);
            ptx
        }),
        _ => ptx,
    }
}

/// Reports an image that has no pinned companion (only with `LELEKA_SM86_TRACE`).
#[cfg(feature = "sm86")]
fn trace_passed_through(ptx: &[u8]) {
    if crate::settings::var_os("LELEKA_SM86_TRACE").is_some() {
        let end = ptx.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let d = crate::qwen_ffi::sha256(&ptx[..end]);
        eprintln!(
            "sm86: no companion for an image of {end} bytes (sha256 {:02x}{:02x}{:02x}{:02x}..); passed through",
            d[0], d[1], d[2], d[3]
        );
    }
}

/// The pinned sm_86 companion of a sealed sm_120 image, if there is one.
#[cfg(feature = "sm86")]
pub(crate) fn companion_for(ptx: &[u8]) -> Option<&'static [u8]> {
    // some assets are stored with their own NUL and then get another from `concat!(.., "\0")`: strip every terminal NUL
    let end = ptx.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    let body = &ptx[..end];
    let key = crate::qwen_ffi::sha256(body);
    let table = crate::sm86_table::COMPANIONS;
    let at = table.binary_search_by(|c| c.key.cmp(&key)).ok()?;
    let c = &table[at];
    let pinned = crate::sealed_ptx::pinned(c.ptx, Some((c.len, c.sha)));
    if pinned.is_some() && crate::settings::var_os("LELEKA_SM86_TRACE").is_some() {
        eprintln!("sm86: companion {} ({} bytes) replaces the sealed sm_120 image", c.name, c.len - 1);
    }
    pinned
}
