//! The governor over a scripted host and a manual clock (STRA-338 S14): rising, falling and flapping pressure, the
//! once-a-second shed step and the stale-sampler fallback, with no wall-clock sleeps.

use super::*;
use crate::pressure_port::ScriptedPressure;
use leleka_obs::time::ManualClock;

const SHAPE: RequestShape = RequestShape {
    prompt_tokens: 1000,
    max_new_tokens: 100,
    max_context: 262_144,
};

/// A governor whose host reads `available_mib` one reading per probe, on a clock that stands still.
fn scripted(available_mib: &[u64]) -> (Governor, ManualClock) {
    let clock = ManualClock::new();
    let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
    cfg.log = false;
    let g = Governor::with_parts(
        cfg,
        ScriptedPressure::available_mib(available_mib),
        AnyClock::from(clock.clone()),
    );
    g.set_prefix_budget(8 * GIB);
    (g, clock)
}

fn levels_after(g: &Governor, samples: u64) -> Vec<Level> {
    (0..samples)
        .map(|i| {
            g.sample_at(1000 * (i + 1));
            g.level()
        })
        .collect()
}

#[test]
fn pressure_that_rises_steps_up_at_once_and_one_level_at_a_time_down_after_three_calm_samples() {
    let mut script = vec![20_000, 3000, 1024];
    script.extend([30_000; 6]);
    let (g, _clock) = scripted(&script);
    let seen = levels_after(&g, script.len() as u64);
    use Level::{Normal, Reject, Shed};
    assert_eq!(
        seen,
        [
            Normal, Shed, Reject, Reject, Reject, Shed, Shed, Shed, Normal
        ]
    );
    assert_eq!(g.report()["counters"]["level_changes"], 4);
}

#[test]
fn a_host_that_flaps_around_the_soft_floor_never_steps_down() {
    let script: Vec<u64> = (0..10)
        .map(|i| if i % 2 == 0 { 3000 } else { 20_000 })
        .collect();
    let (g, _clock) = scripted(&script);
    let seen = levels_after(&g, script.len() as u64);
    assert!(seen.iter().all(|level| *level == Level::Shed), "{seen:?}");
    let report = g.report();
    assert_eq!(
        report["counters"]["level_changes"], 1,
        "one transition, then held: {report}"
    );
    assert_eq!(report["counters"]["samples"], 10);
}

#[test]
fn three_calm_samples_in_a_row_after_flapping_lift_the_shed() {
    let (g, _clock) = scripted(&[3000, 20_000, 3000, 20_000, 20_000, 20_000]);
    let seen = levels_after(&g, 6);
    use Level::{Normal, Shed};
    assert_eq!(seen, [Shed, Shed, Shed, Shed, Shed, Normal]);
}

#[test]
fn the_prefix_budget_steps_down_a_quarter_once_per_second_of_the_clock() {
    let (g, clock) = scripted(&[3000]);
    g.sample_at(0);
    assert_eq!(g.directive(8 * GIB).prefix_budget, Some(6 * GIB));
    assert_eq!(
        g.directive(6 * GIB).prefix_budget,
        Some(6 * GIB),
        "no second step in the same instant"
    );
    clock.advance_ms(999);
    assert_eq!(
        g.directive(6 * GIB).prefix_budget,
        Some(6 * GIB),
        "999 ms is not a second"
    );
    clock.advance_ms(1);
    assert_eq!(g.directive(6 * GIB).prefix_budget, Some(6 * GIB / 4 * 3));
    assert_eq!(g.report()["counters"]["shed_steps"], 2);
}

#[test]
fn the_uptime_in_the_report_is_the_clock_since_the_governor_was_built() {
    let (g, clock) = scripted(&[20_000]);
    assert_eq!(g.report()["uptime_ms"], 0);
    clock.advance_ms(2500);
    assert_eq!(g.report()["uptime_ms"], 2500);
}

#[test]
fn a_stuck_reject_is_lifted_by_the_requests_themselves_once_the_sampler_is_five_intervals_stale() {
    let mut script = vec![1024];
    script.extend([30_000; 8]);
    let (g, clock) = scripted(&script);
    g.sample_at(0);
    assert_eq!(g.level(), Level::Reject);
    let stale = Duration::from_millis(g.config().sample_interval_ms * 5 + 1);
    // not stale yet: the gate stays shut and no sample is taken on the request's behalf
    clock.advance(stale / 2);
    assert!(matches!(g.admit(&SHAPE), Admission::Refuse(_)));
    assert_eq!(g.report()["counters"]["samples"], 1);
    // each stale admit takes one calm sample; the third lifts one level and the request is admitted
    for _ in 0..2 {
        clock.advance(stale);
        assert!(matches!(g.admit(&SHAPE), Admission::Refuse(_)));
    }
    clock.advance(stale);
    assert_eq!(g.admit(&SHAPE), Admission::Admit);
    assert_eq!(g.level(), Level::Shed);
}

#[test]
fn admission_follows_the_level_the_scripted_host_drives_it_to() {
    // normal, then shed (requests are still served), then reject (503 with a Retry-After); an admit that gets past the
    // level reads the host once more for its own transient, a refusal by level does not
    let (g, _clock) = scripted(&[20_000, 20_000, 3000, 3000, 1024]);
    g.sample_at(1000);
    assert_eq!(g.admit(&SHAPE), Admission::Admit);
    g.sample_at(2000);
    assert_eq!(g.level(), Level::Shed);
    assert_eq!(g.admit(&SHAPE), Admission::Admit, "shedding still serves");
    g.sample_at(3000);
    let Admission::Refuse(refusal) = g.admit(&SHAPE) else {
        panic!("rejecting must refuse")
    };
    assert_eq!((refusal.status, refusal.code), (503, "memory_pressure"));
    assert!(refusal.retry_after_secs >= 5, "{refusal:?}");
    let report = g.report();
    assert_eq!(report["counters"]["admitted"], 2);
    assert_eq!(report["counters"]["rejected_memory_pressure"], 1);
}

#[test]
fn a_request_whose_own_transient_would_cross_the_hard_floor_is_refused_on_the_scripted_host() {
    // 2.1 GiB available: above the 2 GiB hard floor, but the 256 MiB transient of one request would cross it
    let (g, _clock) = scripted(&[2150]);
    let Admission::Refuse(refusal) = g.admit(&SHAPE) else {
        panic!("must refuse")
    };
    assert_eq!(refusal.code, "memory_pressure");
    assert!(
        refusal.message.contains("hard floor"),
        "{}",
        refusal.message
    );
}

#[test]
fn a_context_that_can_never_fit_is_a_400_and_does_not_read_the_host() {
    let (g, _clock) = scripted(&[20_000]);
    let Admission::Refuse(refusal) = g.admit(&RequestShape {
        prompt_tokens: 262_144,
        ..SHAPE
    }) else {
        panic!()
    };
    assert_eq!(
        (refusal.status, refusal.code),
        (400, "context_length_exceeded")
    );
    assert_eq!(g.report()["counters"]["rejected_context"], 1);
}
