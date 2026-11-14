//! Small helpers of the driver table: dlclose on Drop, mapping a driver return code to an error, the host function
//! that raises a flag word, and the no-op callback and LELEKA_CB_WARMUP switch used to warm the callback thread.

use super::{Error, Library, Raise, Result, c_void};

impl Drop for Library {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is the live, non-null dlopen handle; closed once when the table (or a failed `load`)
            // drops.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
}
pub(super) fn check(name: &'static str, n: i32) -> Result<()> {
    if n == 0 { Ok(()) } else { Err(Error::Driver { operation: name, code: n }) }
}
/// `cudaLaunchHostFunc` body of `Verifier::fetch_dma`: `raise_flag(flag, value)` (only rises).
pub(super) unsafe extern "C" fn raise_after_copies(data: *mut c_void) {
    // SAFETY: `data` is the Box leaked by `raise_u32_after` for exactly this one call.
    let raise = unsafe { Box::from_raw(data.cast::<Raise>()) };
    // SAFETY: the word is a 4-byte-aligned mapped host allocation the verifier bank keeps alive until the
    // context is synchronized at its close, after every host function of its streams has run.
    let word = unsafe { &*(raise.word as *const std::sync::atomic::AtomicU32) };
    word.fetch_max(raise.value, std::sync::atomic::Ordering::SeqCst);
}
/// The no-op host function of the callback-thread warm-up.
#[cfg(target_os = "linux")]
pub(super) unsafe extern "C" fn noop_host_fn(_: *mut c_void) {}
/// `LELEKA_CB_WARMUP=off|0|no` skips the warm-up of [`Api::warm_callback_thread`] (A/B arm; docs/upstream-port-plan.md
/// row 0.6).
#[cfg(target_os = "linux")]
pub(super) fn callback_warmup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(crate::settings::var("LELEKA_CB_WARMUP").as_deref(), Ok("off" | "0" | "no")))
}
