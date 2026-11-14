//! Tests of the pressure monitor: escalation at once below the floors, stepping down only after calm samples
//! and the hysteresis margin, unknown memory holding shed, PSI stalls, cgroup OOM events and swap-out storms.

use super::*;
use crate::plan::GIB;
use crate::procfs::PsiLine;

fn monitor() -> Monitor {
    Monitor::new(Policy::for_host(121 * GIB, false))
}
fn avail(m: &mut Monitor, at_ms: u64, bytes: u64) -> Option<Transition> {
    m.update(&Sample { at_ms, available: Some(bytes), ..Sample::default() })
}

#[test]
fn plenty_of_memory_stays_normal() {
    let mut m = monitor();
    for i in 0..10 {
        assert!(avail(&mut m, i * 1000, 20 * GIB).is_none());
    }
    assert_eq!(m.level(), Level::Normal);
}

#[test]
fn dropping_below_the_floors_escalates_at_once() {
    let mut m = monitor();
    let t = avail(&mut m, 0, 3 * GIB).unwrap();
    assert_eq!((t.from, t.to), (Level::Normal, Level::Shed));
    assert!(t.reason.0.contains("soft floor"), "{:?}", t.reason);
    let t = avail(&mut m, 1000, GIB).unwrap();
    assert_eq!((t.from, t.to), (Level::Shed, Level::Reject));
    assert_eq!(m.retry_after_secs(), 15);
}

#[test]
fn stepping_down_needs_calm_samples_and_the_hysteresis_margin() {
    let mut m = monitor();
    avail(&mut m, 0, GIB);
    assert_eq!(m.level(), Level::Reject);
    // just above the hard floor but inside the hysteresis band: stays
    for i in 1..10 {
        assert!(avail(&mut m, i * 1000, 2 * GIB + GIB / 2).is_none(), "inside the band at sample {i}");
    }
    assert_eq!(m.level(), Level::Reject);
    // clearly above hard + margin, below soft: steps down to Shed after 3 calm samples
    assert!(avail(&mut m, 20_000, 3 * GIB + GIB / 2).is_none());
    assert!(avail(&mut m, 21_000, 3 * GIB + GIB / 2).is_none());
    let t = avail(&mut m, 22_000, 3 * GIB + GIB / 2).unwrap();
    assert_eq!((t.from, t.to), (Level::Reject, Level::Shed));
    // and to Normal only well above the soft floor + margin
    for i in 0..2 {
        assert!(avail(&mut m, 30_000 + i * 1000, 6 * GIB).is_none());
    }
    let t = avail(&mut m, 33_000, 6 * GIB).unwrap();
    assert_eq!(t.to, Level::Normal);
}

#[test]
fn one_calm_sample_between_bad_ones_does_not_step_down() {
    let mut m = monitor();
    avail(&mut m, 0, 3 * GIB);
    for i in 0..6u64 {
        let a = if i % 2 == 0 { 20 * GIB } else { 3 * GIB };
        avail(&mut m, 1000 * (i + 1), a);
    }
    assert_eq!(m.level(), Level::Shed);
}

#[test]
fn unknown_available_memory_holds_shed() {
    let mut m = monitor();
    let t = m.update(&Sample::default()).unwrap();
    assert_eq!(t.to, Level::Shed);
    assert!(t.reason.0.contains("unknown"));
    for i in 1..10 {
        assert!(m.update(&Sample { at_ms: i * 1000, ..Sample::default() }).is_none());
    }
    assert_eq!(m.level(), Level::Shed);
}

#[test]
fn psi_stalls_shed_and_reject_independent_of_available_memory() {
    let mut m = monitor();
    let psi = |some: f64, full: f64| {
        Some(Psi {
            some: PsiLine { avg10: some, ..Default::default() },
            full: PsiLine { avg10: full, ..Default::default() },
        })
    };
    // above the PSI guard (3 x the soft floor) stalls are not about us: a page-cache reader on a host with 30 GiB free
    // changes nothing
    assert!(
        m.update(&Sample { at_ms: 0, available: Some(30 * GIB), psi: psi(60.0, 20.0), ..Sample::default() }).is_none()
    );
    assert_eq!(m.level(), Level::Normal);
    // below it they count, independently of the floors
    let t =
        m.update(&Sample { at_ms: 1000, available: Some(10 * GIB), psi: psi(30.0, 0.0), ..Sample::default() }).unwrap();
    assert_eq!(t.to, Level::Shed);
    assert!(t.reason.0.contains("PSI some"));
    let t =
        m.update(&Sample { at_ms: 2000, available: Some(10 * GIB), psi: psi(40.0, 9.0), ..Sample::default() }).unwrap();
    assert_eq!(t.to, Level::Reject);
    a_quiet_psi_recovers_after_the_calm_samples(&mut m, psi(0.0, 0.0));
}

fn a_quiet_psi_recovers_after_the_calm_samples(m: &mut Monitor, quiet: Option<Psi>) {
    for i in 0..3 {
        m.update(&Sample { at_ms: 3000 + i * 1000, available: Some(10 * GIB), psi: quiet, ..Sample::default() });
    }
    assert_eq!(m.level(), Level::Shed);
}

#[test]
fn cgroup_oom_and_high_events_escalate_by_their_delta() {
    let mut m = monitor();
    let ev = |high, max, oom, kill| Some(CgroupEvents { low: 0, high, max, oom, oom_kill: kill });
    assert!(
        m.update(&Sample { at_ms: 0, available: Some(30 * GIB), events: ev(5, 5, 0, 0), ..Sample::default() })
            .is_none(),
        "the first reading is the baseline"
    );
    assert!(
        m.update(&Sample { at_ms: 1000, available: Some(30 * GIB), events: ev(5, 5, 0, 0), ..Sample::default() })
            .is_none()
    );
    let t = m
        .update(&Sample { at_ms: 2000, available: Some(30 * GIB), events: ev(6, 5, 0, 0), ..Sample::default() })
        .unwrap();
    assert_eq!(t.to, Level::Shed);
    let t = m
        .update(&Sample { at_ms: 3000, available: Some(30 * GIB), events: ev(6, 5, 1, 0), ..Sample::default() })
        .unwrap();
    assert_eq!(t.to, Level::Reject);
    assert_eq!(m.observed.cgroup_oom_delta, 1);
}

#[test]
fn a_swap_out_storm_sheds() {
    let mut m = monitor();
    m.update(&Sample { at_ms: 0, available: Some(30 * GIB), pswpout: Some(1000), ..Sample::default() });
    let t = m
        .update(&Sample { at_ms: 1000, available: Some(30 * GIB), pswpout: Some(1000 + 100_000), ..Sample::default() })
        .unwrap();
    assert_eq!(t.to, Level::Shed);
    assert_eq!(m.observed.swapout_pages_per_s, Some(100_000));
}
