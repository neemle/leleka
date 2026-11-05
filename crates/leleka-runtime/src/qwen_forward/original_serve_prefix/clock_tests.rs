//! The retention clock of the prefix cache on a manual clock (STRA-338 S14).

use super::tests::{Fake, G, cfg, request};
use super::*;
use leleka_obs::time::ManualClock;

/// The retention clock is the one the cache was built with (STRA-338 S14): a session survives exactly its retention.
#[test]
fn idle_checkpoints_expire_when_the_clock_passes_the_retention_and_not_before() {
    let clock = ManualClock::new();
    let mut s =
        PrefixServe::new(cfg(), 1024, 1 << 30, "test").with_clock(AnyClock::from(clock.clone()));
    let retention = cfg().policy.retention_ms;
    assert!(
        retention > 0,
        "the default policy retains sessions for a finite time"
    );
    let mut d = Fake::new();
    let prompt: Vec<i32> = (0..(3 * G + 10) as i32).collect();
    request(&mut s, &mut d, &prompt, None);
    let nodes = s.store().node_count();
    assert!(nodes > 0, "the request left checkpoints");
    clock.advance_ms(retention);
    assert_eq!(
        s.expire_idle(),
        0,
        "at exactly the retention the session is still kept"
    );
    assert_eq!(s.store().node_count(), nodes);
    clock.advance_ms(1);
    assert_eq!(
        s.expire_idle(),
        nodes,
        "one millisecond past it every idle node goes"
    );
    assert_eq!(s.store().node_count(), 0);
}

#[test]
fn a_request_renews_the_retention_of_the_checkpoints_it_used() {
    let clock = ManualClock::new();
    let mut s =
        PrefixServe::new(cfg(), 1024, 1 << 30, "test").with_clock(AnyClock::from(clock.clone()));
    let retention = cfg().policy.retention_ms;
    let mut d = Fake::new();
    let prompt: Vec<i32> = (0..(3 * G + 10) as i32).collect();
    request(&mut s, &mut d, &prompt, None);
    clock.advance_ms(retention - 1);
    let (start, _) = request(&mut s, &mut d, &prompt, None);
    assert!(
        start.is_some(),
        "the second request resumed from a checkpoint"
    );
    // the first request's other nodes are now older than the retention, the ones the second request used are not
    clock.advance_ms(retention - 1);
    s.expire_idle();
    let kept = s.store().node_count();
    assert!(
        kept > 0,
        "the checkpoints the second request used outlive the first request's retention"
    );
    clock.advance_ms(2);
    assert_eq!(
        s.expire_idle(),
        kept,
        "and go when their own retention is over"
    );
}
