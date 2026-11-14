//! Operator profile of the driver's host-side spans (`LELEKA_SERVE_PROFILE=1`, off by default), summed per thread
//! and printed by the runtime's serve profile next to its own spans. Inclusive wall-clock; nested spans are not
//! additive. When the switch is off a span is one cached boolean test.
use crate::env_switch::{EnvSwitch, rules};
use std::cell::RefCell;
use std::time::Instant;

/// `LELEKA_SERVE_PROFILE` set to anything but `0`, read once.
#[inline]
pub fn enabled() -> bool {
    static SERVE_PROFILE: EnvSwitch = EnvSwitch::new("LELEKA_SERVE_PROFILE", rules::is_text_not_empty_and_not_zero);
    SERVE_PROFILE.get()
}

thread_local! {
    static SUMS: RefCell<Vec<(&'static str, f64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// A running span; its time is added to `name` when it is dropped.
pub struct Span {
    name: &'static str,
    started: Option<Instant>,
}
impl Span {
    #[inline]
    pub fn stop(&mut self) {
        if let Some(started) = self.started.take() {
            add(self.name, started.elapsed().as_secs_f64() * 1e3);
        }
    }
}
impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            add(self.name, started.elapsed().as_secs_f64() * 1e3);
        }
    }
}

/// Start a span (a no-op unless the profile is on).
#[inline]
pub fn span(name: &'static str) -> Span {
    Span { name, started: enabled().then(Instant::now) }
}

/// Add `ms` to `name` (one call).
#[inline]
pub fn add(name: &'static str, ms: f64) {
    if enabled() {
        add_enabled(name, ms);
    }
}
fn add_enabled(name: &'static str, ms: f64) {
    SUMS.with(|sums| {
        let mut sums = sums.borrow_mut();
        match sums.iter_mut().find(|(n, _, _)| *n == name) {
            Some(entry) => {
                entry.1 += ms;
                entry.2 += 1;
            }
            None => sums.push((name, ms, 1)),
        }
    });
}

/// The sums since the last call, `(name, total ms, count)`, and reset them.
pub fn take() -> Vec<(&'static str, f64, u64)> {
    SUMS.with(|sums| std::mem::take(&mut *sums.borrow_mut()))
}
