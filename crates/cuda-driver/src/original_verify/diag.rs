//! Public live Verifier release/diagnostic owner (verify.cpp `diag`,
//! `release_gpu_waits` and the `g_live` / `g_diag_verifier` registry, #251/#267).
//!
//! The CUDA objects stay single-thread-affine inside `OriginalVerifier`. What a
//! watchdog thread may legitimately do in Original is only (a) read the mapped
//! host words the window's spin kernels poll and (b) store `UINT32_MAX` into
//! them, which needs no driver call. This registry owns exactly those mapped
//! host addresses plus a few atomics; the owner thread deregisters BEFORE it
//! closes the mapped allocations, and both happen under one lock, so a watchdog
//! can never touch freed memory. It carries no stream, graph or readiness
//! capability and never mints a completed-window receipt.
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Host words of one verifier's window: doorbell `seq`, served flag (M), GPU-plan
/// flag (A) and PCIe-copies flag (B).
#[derive(Clone, Copy, Debug)]
pub(super) struct HostWords {
    pub seq: usize,
    pub served: usize,
    pub plan: usize,
    pub copies: usize,
}

struct Shared {
    words: HostWords,
    released: AtomicBool,
    active: AtomicBool,
    rows: AtomicUsize,
    first_position: AtomicU64,
    layer_step: AtomicU32,
}

static REGISTRY: Mutex<Vec<Arc<Shared>>> = Mutex::new(Vec::new());

fn registry() -> MutexGuard<'static, Vec<Arc<Shared>>> {
    // A panicked diagnostic writer must not disable the stall watchdog.
    REGISTRY.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[allow(unsafe_code)]
fn load(address: usize) -> u32 {
    // SAFETY: `address` is a 4-aligned mapped-host word kept alive by its
    // verifier until that verifier deregisters (under the registry lock).
    unsafe { AtomicU32::from_ptr(address as *mut u32).load(Ordering::SeqCst) }
}
#[allow(unsafe_code)]
fn raise_to_max(address: usize) {
    // SAFETY: as above. fetch_max can only raise, exactly like a late host
    // function raising flag B after the release.
    unsafe { AtomicU32::from_ptr(address as *mut u32).fetch_max(u32::MAX, Ordering::SeqCst) };
}

/// One snapshot of the window the watchdog asks about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalVerifyDiag {
    pub rows: usize,
    pub first_position: u64,
    /// `want` of the layer step the host is serving (1-based ring number).
    pub host_layer_step: u32,
    pub gpu_rang: u32,
    pub served: u32,
    pub plan: u32,
    pub copies: u32,
    /// The window is in flight; otherwise these are the LAST window's numbers.
    pub current: bool,
    pub released: bool,
}
impl OriginalVerifyDiag {
    /// Same line as `Verifier::diag` (#31).
    pub fn write_to(&self, f: &mut (impl Write + ?Sized)) -> std::io::Result<()> {
        writeln!(
            f,
            "  verify window{}: {} tokens at position {}, host at layer step {}; the GPU rang {}; \
             flags: served {}, plan (A) {}, copies (B) {}",
            if self.current { "" } else { " (last window, not the current stage)" },
            self.rows,
            self.first_position,
            self.host_layer_step,
            self.gpu_rang,
            self.served,
            self.plan,
            self.copies
        )
    }
}
fn snapshot(s: &Shared) -> OriginalVerifyDiag {
    OriginalVerifyDiag {
        rows: s.rows.load(Ordering::SeqCst),
        first_position: s.first_position.load(Ordering::SeqCst),
        host_layer_step: s.layer_step.load(Ordering::SeqCst),
        gpu_rang: load(s.words.seq),
        served: load(s.words.served),
        plan: load(s.words.plan),
        copies: load(s.words.copies),
        current: s.active.load(Ordering::SeqCst),
        released: s.released.load(Ordering::SeqCst),
    }
}

/// Owner-thread registration. Dropping it deregisters under the lock.
pub(super) struct Registration {
    shared: Arc<Shared>,
}
impl Registration {
    pub(super) fn new(words: HostWords) -> Self {
        let shared = Arc::new(Shared {
            words,
            released: AtomicBool::new(false),
            active: AtomicBool::new(false),
            rows: AtomicUsize::new(0),
            first_position: AtomicU64::new(0),
            layer_step: AtomicU32::new(0),
        });
        registry().push(Arc::clone(&shared));
        Self { shared }
    }
    pub(super) fn begin_window(&self, rows: usize, first_position: u64) {
        self.shared.rows.store(rows, Ordering::SeqCst);
        self.shared.first_position.store(first_position, Ordering::SeqCst);
        self.shared.layer_step.store(0, Ordering::SeqCst);
        self.shared.active.store(true, Ordering::SeqCst);
    }
    pub(super) fn layer_step(&self, want: u32) {
        self.shared.layer_step.store(want, Ordering::SeqCst);
    }
    pub(super) fn end_window(&self) {
        self.shared.active.store(false, Ordering::SeqCst);
    }
    /// No window yet: the numbers of a freshly registered verifier (a re-armed one starts the next request there).
    pub(super) fn reset_window(&self) {
        self.shared.rows.store(0, Ordering::SeqCst);
        self.shared.first_position.store(0, Ordering::SeqCst);
        self.shared.layer_step.store(0, Ordering::SeqCst);
        self.shared.active.store(false, Ordering::SeqCst);
    }
    /// Raised by the owner (or a watchdog); later windows are refused.
    pub(super) fn is_released(&self) -> bool {
        self.shared.released.load(Ordering::SeqCst)
    }
    pub(super) fn mark_released(&self) {
        self.shared.released.store(true, Ordering::SeqCst);
    }
    pub(super) fn snapshot(&self) -> OriginalVerifyDiag {
        snapshot(&self.shared)
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        registry().retain(|s| !Arc::ptr_eq(s, &self.shared));
    }
}

/// Every live verifier's diagnostic line source (the watchdog's view).
pub fn original_verify_diagnostics() -> Vec<OriginalVerifyDiag> {
    registry().iter().map(|s| snapshot(s)).collect()
}
/// `diag_active_verifier` for all live verifiers.
pub fn write_original_verify_diagnostics(f: &mut (impl Write + ?Sized)) -> std::io::Result<()> {
    for d in original_verify_diagnostics() {
        d.write_to(f)?;
    }
    Ok(())
}
pub fn original_verify_live_count() -> usize {
    registry().len()
}

/// #267 `release_live_verifiers`: raise every flag every live window's spin
/// kernels wait on past any ring, then wait up to `timeout` for the windows to
/// leave the GPU. The released verifiers refuse every later window. Returns
/// true when no window remained in flight. Needs no driver call, so it is safe
/// from the serve watchdog thread while the owner thread is blocked in a sync.
pub fn original_verify_release_live(timeout: Duration, note: Option<&mut dyn Write>) -> bool {
    let live = raise_all_released();
    // Measurement timer, not decision logic (instant-now exception in architecture.json).
    let start = Instant::now();
    let drained = wait_drained(&live, start, timeout);
    if let Some(f) = note {
        note_released(f, drained, start, timeout);
    }
    drained
}

/// Marks every live verifier released and raises the flags its spin kernels wait on; returns them.
fn raise_all_released() -> Vec<Arc<Shared>> {
    let guard = registry();
    for s in guard.iter() {
        s.released.store(true, Ordering::SeqCst);
        for a in [s.words.served, s.words.plan, s.words.copies] {
            raise_to_max(a);
        }
    }
    guard.iter().cloned().collect()
}

/// Waits up to `timeout` for every window to leave the GPU; whether none remained in flight.
fn wait_drained(live: &[Arc<Shared>], start: Instant, timeout: Duration) -> bool {
    let mut drained = true;
    for s in live {
        while s.active.load(Ordering::SeqCst) {
            if start.elapsed() > timeout {
                drained = false;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    drained
}

fn note_released(f: &mut (impl Write + ?Sized), drained: bool, start: Instant, timeout: Duration) {
    let _ = if drained {
        writeln!(
            f,
            "strata: released the verify window's GPU waits (#267): the GPU finished in {} ms",
            start.elapsed().as_millis()
        )
    } else {
        writeln!(
            f,
            "strata: released the verify window's GPU waits (#267): the GPU did not finish within {} s",
            timeout.as_secs()
        )
    };
    let _ = f.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    // The registry is process-global (as in Original): serialize these tests.
    static SERIAL: Mutex<()> = Mutex::new(());
    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|p| p.into_inner())
    }

    // Heap words stand in for the mapped-host words: same 4-aligned u32 access.
    fn words() -> (Box<[AtomicU32; 4]>, HostWords) {
        let b: Box<[AtomicU32; 4]> = Box::new(std::array::from_fn(|_| AtomicU32::new(0)));
        let a = |i: usize| &b[i] as *const AtomicU32 as usize;
        let w = HostWords { seq: a(0), served: a(1), plan: a(2), copies: a(3) };
        (b, w)
    }

    fn snapshot_after_a_window(r: &Registration, cells: &[AtomicU32; 4]) -> OriginalVerifyDiag {
        r.begin_window(4, 1234);
        r.layer_step(7);
        cells[0].store(6, Ordering::SeqCst);
        cells[1].store(5, Ordering::SeqCst);
        r.snapshot()
    }

    #[test]
    fn diag_line_matches_original_format_and_tracks_window() {
        let _serial = serial();
        let (cells, w) = words();
        let r = Registration::new(w);
        let d = snapshot_after_a_window(&r, &cells);
        assert_eq!((d.rows, d.first_position, d.host_layer_step, d.gpu_rang), (4, 1234, 7, 6));
        assert!(d.current);
        let mut out = Vec::new();
        d.write_to(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            concat!(
                "  verify window: 4 tokens at position 1234, host at layer step 7; the GPU rang 6; ",
                "flags: served 5, plan (A) 0, copies (B) 0\n"
            )
        );
        r.end_window();
        let mut out = Vec::new();
        r.snapshot().write_to(&mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("(last window, not the current stage)"));
    }

    #[test]
    fn a_rearmed_registration_reports_no_window_until_the_next_one_begins() {
        let _serial = serial();
        let (cells, w) = words();
        let r = Registration::new(w);
        let used = snapshot_after_a_window(&r, &cells);
        assert!(used.current && used.rows == 4);
        // the mapped words are zeroed by the bank's re-arm; the registry's own numbers by this
        for cell in cells.iter() {
            cell.store(0, Ordering::SeqCst);
        }
        r.reset_window();
        let fresh = r.snapshot();
        assert_eq!((fresh.rows, fresh.first_position, fresh.host_layer_step), (0, 0, 0));
        assert_eq!((fresh.gpu_rang, fresh.served, fresh.plan, fresh.copies), (0, 0, 0, 0));
        assert!(!fresh.current && !fresh.released);
        r.begin_window(2, 99);
        assert_eq!((r.snapshot().rows, r.snapshot().first_position, r.snapshot().host_layer_step), (2, 99, 0));
    }

    #[test]
    fn release_raises_every_flag_past_any_ring_and_waits_for_the_window() {
        let _serial = serial();
        let (cells, w) = words();
        let r = Registration::new(w);
        r.begin_window(2, 0);
        cells[3].store(9, Ordering::SeqCst);
        let shared = Arc::clone(&r.shared);
        let ender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            shared.active.store(false, Ordering::SeqCst);
        });
        let mut note = Vec::new();
        let drained = original_verify_release_live(Duration::from_secs(5), Some(&mut note));
        ender.join().unwrap();
        assert!(drained);
        assert!(r.is_released());
        for i in 1..4 {
            assert_eq!(cells[i].load(Ordering::SeqCst), u32::MAX);
        }
        // the doorbell sequence is the GPU's own and is never touched
        assert_eq!(cells[0].load(Ordering::SeqCst), 0);
        assert!(String::from_utf8(note).unwrap().contains("the GPU finished"));
    }

    #[test]
    fn release_reports_a_window_that_never_leaves_the_gpu() {
        let _serial = serial();
        let (_cells, w) = words();
        let r = Registration::new(w);
        r.begin_window(2, 0);
        let drained = original_verify_release_live(Duration::from_millis(20), None);
        assert!(!drained);
        r.end_window();
    }

    #[test]
    fn deregistration_removes_the_verifier_from_the_watchdog_view() {
        let _serial = serial();
        let (_cells, w) = words();
        let before = original_verify_live_count();
        let r = Registration::new(w);
        assert!(original_verify_live_count() >= before + 1);
        drop(r);
        assert_eq!(original_verify_live_count(), before);
    }
}
