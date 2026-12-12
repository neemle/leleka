//! Run-time policy of the per-architecture PTX layer: the stream-K on/off switch (env vars and marker files), the
//! forced SM count and chunk-drain diagnostics, the compute-capability gates, and the sm_86 companion image lookup.

use super::STREAM_K_AVOIDED;
use super::imp;
use leleka_model_profile::GpuGeneration;

/// STRA-235: the grouped / MTP / resident MMQ launch one block per tile instead of the stream-K grid of `sms` blocks
/// (no split of the K loop, no fixup kernel). On by default for an sm_86-class device (latched by
/// `latch_stream_k_policy`, called where the owners of those kernels are built with the device's context current);
/// `LELEKA_MMQ_STREAMK=1` restores the stream-K grid there; `LELEKA_MMQ_NO_STREAMK=1` forces it everywhere, and so
/// does the existence of the file named by `LELEKA_MMQ_NO_STREAMK_FILE` (looked at most every 250 ms, so an A/B can
/// switch arms inside one engine). On a native sm_120 device with none of these set it is false and every grid is
/// exactly the one of the sealed code.
pub(crate) fn stream_k_off() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let fixed = crate::settings::MMQ_NO_STREAMK.get();
    if crate::settings::STREAM_K_MARKERS.any_named() {
        let [no_streamk, streamk] = crate::settings::STREAM_K_MARKERS.all_present();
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
    crate::settings::CHUNK_DRAIN.get() || crate::settings::CHUNK_DRAIN_MARKER.present(0)
}

/// Decide the default of [`stream_k_off`] for the device that is current on this thread (needs a current context).
pub(crate) fn latch_stream_k_policy() {
    if crate::settings::var_os("LELEKA_MMQ_STREAMK").is_some_and(|v| v != "0") {
        return;
    }
    if !native_sm120() {
        STREAM_K_AVOIDED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Accept the compute-capability major of the scalar-MTP and prefill modules (sm_120 sealed, or an sm_86-class
/// device through the companions).
#[inline]
pub(crate) fn cc_major_ok(major: i32) -> bool {
    (8..=12).contains(&major)
}

/// Accept the (major, minor) of the MMQ resident modules (sm_120 exactly, or an sm_86-class device).
#[inline]
pub(crate) fn mmq_cc_ok(major: i32, minor: i32) -> bool {
    (major, minor) == (12, 0) || companion_cc(major, minor)
}

/// Devices the sm_86 companions are valid for: PTX built for sm_86 loads on every device with cc >= 8.6, and the
/// sealed sm_120 image keeps the cc 12.x devices.
#[inline]
pub(crate) fn companion_cc(major: i32, minor: i32) -> bool {
    GpuGeneration::of_compute_capability(major, minor) == Some(GpuGeneration::Sm86)
}

/// The sealed image can be loaded by the current device: on an sm_86-class device only if a pinned companion exists.
/// Needs a current context.
pub(crate) fn loadable(ptx: &[u8]) -> bool {
    match imp::current_cc() {
        Some((major, minor)) if companion_cc(major, minor) => companion_for(ptx).is_some(),
        Some(_) => true,
        None => false,
    }
}

/// The current device runs the sealed sm_120 images natively (cc >= 12). Needs a current context.
pub(crate) fn native_sm120() -> bool {
    matches!(imp::current_cc(), Some((major, _)) if major >= 12)
}

pub(crate) fn image(ptx: &[u8]) -> &[u8] {
    let Some((major, minor)) = imp::current_cc() else {
        return ptx;
    };
    if let Some(swapped) = crate::q4lite::set_image(super::active_kernel_set(), ptx, major, minor) {
        return swapped;
    }
    if !companion_cc(major, minor) {
        return ptx;
    }
    companion_for(ptx).unwrap_or_else(|| {
        trace_passed_through(ptx);
        ptx
    })
}

/// The pinned image of a module only the Qwen4-35B kernel set has, for the current device; `None` under any other set.
pub(crate) fn added_image(name: &str) -> Option<&'static [u8]> {
    if super::active_kernel_set().id != leleka_model_profile::QWEN4_35B.id {
        return None;
    }
    let (major, minor) = imp::current_cc()?;
    crate::q4lite::q4_lite_added_module(name, GpuGeneration::of_compute_capability(major, minor)?)
}

/// Reports an image that has no pinned companion (only with `LELEKA_SM86_TRACE`).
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
