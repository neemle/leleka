//! The wall clock and elapsed seconds stamped on the monitor's records, and the clipping of captured text to `CAP`
//! bytes at a character boundary.

use super::{CAP, Instant, SystemTime, UNIX_EPOCH};

pub(super) fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

pub(super) fn seconds(since: Instant) -> f64 {
    (since.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}

/// Append `add` to `target` without exceeding [`CAP`] bytes (cut at a character boundary); true when something was left
/// out.
pub(super) fn append_clipped(target: &mut String, flag: &mut bool, add: &str) {
    let room = CAP.saturating_sub(target.len());
    if add.len() <= room {
        target.push_str(add);
        return;
    }
    let mut end = room;
    while end > 0 && !add.is_char_boundary(end) {
        end -= 1;
    }
    target.push_str(&add[..end]);
    *flag = true;
}

pub(super) fn clipped(text: &str) -> (String, bool) {
    let mut out = String::new();
    let mut flag = false;
    append_clipped(&mut out, &mut flag, text);
    (out, flag)
}
