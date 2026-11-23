//! Tests of the governor over a fake host: admission, shedding order, hard-floor refusal and recovery, counters and
//! report JSON, validated env overrides, a dead sampler not leaving the gate closed, and the sampler thread.

use super::*;
use crate::host::FakeProc;
use std::sync::RwLock;

/// A host whose meminfo the test can change under the governor.
struct Live(RwLock<FakeProc>);
impl ProcSource for Live {
    fn read(&self, path: &str) -> std::io::Result<String> {
        self.0.read().unwrap().read(path)
    }
    fn count_entries(&self, path: &str) -> std::io::Result<usize> {
        self.0.read().unwrap().count_entries(path)
    }
}
fn live(avail_gib: u64) -> Arc<Live> {
    let mut p = FakeProc::default();
    p.set(
        "/proc/meminfo",
        &format!(
            "MemTotal: {} kB\nMemAvailable: {} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            121 * 1024 * 1024,
            avail_gib * 1024 * 1024
        ),
    );
    p.set("/proc/self/status", "VmRSS: 1000 kB\nThreads: 3\n");
    Arc::new(Live(RwLock::new(p)))
}
fn set_avail(h: &Live, avail_mib: u64) {
    h.0.write().unwrap().set(
        "/proc/meminfo",
        &format!(
            "MemTotal: {} kB\nMemAvailable: {} kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            121 * 1024 * 1024,
            avail_mib * 1024
        ),
    );
}
fn governor(host: Arc<Live>) -> Governor {
    let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
    cfg.log = false;
    let g = Governor::new(cfg, host);
    g.set_prefix_budget(8 * GIB);
    g
}
const SHAPE: RequestShape = RequestShape { prompt_tokens: 1000, max_new_tokens: 100, max_context: 262_144 };

#[test]
fn requests_are_admitted_with_room_and_context_errors_are_400s() {
    let h = live(20);
    let g = governor(h);
    assert_eq!(g.admit(&SHAPE), Admission::Admit);
    let Admission::Refuse(r) = g.admit(&RequestShape { prompt_tokens: 262_144, ..SHAPE }) else { panic!() };
    assert_eq!((r.status, r.code), (400, "context_length_exceeded"));
    assert!(r.message.contains("262144"), "{}", r.message);
    let Admission::Refuse(r) = g.admit(&RequestShape { prompt_tokens: u64::MAX, max_new_tokens: u64::MAX, ..SHAPE })
    else {
        panic!()
    };
    assert_eq!(r.status, 400, "overflow must not wrap into an admit");
}

#[test]
fn shedding_runs_in_order_prefix_cache_first_then_reject_with_retry_after() {
    let h = live(20);
    let g = governor(h.clone());
    assert_eq!(
        g.directive(8 * GIB),
        ShedDirective { level: Level::Normal, prefix_budget: None, drop_conversation: false }
    );
    // below the 4 GiB soft floor: shed in steps of a quarter, one step per second
    set_avail(&h, 3 * 1024);
    let t = g.sample_at(1000).unwrap();
    assert_eq!(t.to, Level::Shed);
    let d = g.directive(8 * GIB);
    assert_eq!(d.level, Level::Shed);
    assert_eq!(d.prefix_budget, Some(6 * GIB));
    assert!(d.drop_conversation);
    assert_eq!(g.directive(6 * GIB).prefix_budget, Some(6 * GIB), "no second step within the same second");
    // requests are still served while only shedding
    assert_eq!(g.admit(&SHAPE), Admission::Admit);
    assert_the_hard_floor_rejects_and_memory_coming_back_restores(&h, &g);
}

fn assert_the_hard_floor_rejects_and_memory_coming_back_restores(h: &Live, g: &Governor) {
    // below the hard floor: everything goes, new requests are refused with Retry-After
    set_avail(h, 1024);
    assert_eq!(g.sample_at(2000).unwrap().to, Level::Reject);
    assert_eq!(g.directive(6 * GIB).prefix_budget, Some(0));
    let Admission::Refuse(r) = g.admit(&SHAPE) else { panic!("must refuse") };
    assert_eq!((r.status, r.code), (503, "memory_pressure"));
    assert!(r.retry_after_secs >= 5);
    // memory comes back: three calm samples per step down, then the configured budget is restored
    set_avail(h, 30 * 1024);
    for i in 0..3 {
        g.sample_at(3000 + i * 1000);
    }
    assert_eq!(g.level(), Level::Shed);
    for i in 0..3 {
        g.sample_at(7000 + i * 1000);
    }
    assert_eq!(g.level(), Level::Normal);
    assert_eq!(g.directive(0).prefix_budget, None, "the configured budget is restored");
    assert_eq!(g.admit(&SHAPE), Admission::Admit);
}

#[test]
fn a_request_whose_own_transient_would_cross_the_hard_floor_is_refused_before_it_starts() {
    // 2.1 GiB available: above the 2 GiB hard floor, but the 256 MiB transient of a request would cross it
    let h = live(20);
    let g = governor(h.clone());
    set_avail(&h, 2150);
    let Admission::Refuse(r) = g.admit(&SHAPE) else { panic!("must refuse") };
    assert_eq!(r.code, "memory_pressure");
    assert!(r.message.contains("hard floor"), "{}", r.message);
}

#[test]
fn counters_and_report_json_describe_the_decisions() {
    let h = live(20);
    let g = governor(h.clone());
    g.admit(&SHAPE);
    set_avail(&h, 1024);
    g.sample_at(1000);
    g.admit(&SHAPE);
    g.admit(&RequestShape { prompt_tokens: 999_999, ..SHAPE });
    let j = g.report();
    assert_eq!(j["version"], 1);
    assert_eq!(j["gate"]["level"], "reject");
    assert!(j["gate"]["retry_after_secs"].as_u64().unwrap() >= 5);
    assert_eq!(j["counters"]["admitted"], 1);
    assert_eq!(j["counters"]["rejected_memory_pressure"], 1);
    assert_eq!(j["counters"]["rejected_context"], 1);
    assert_eq!(j["transitions"].as_array().unwrap().len(), 1);
    assert_eq!(j["policy"]["soft_floor"], 4 * GIB);
    g.publish();
    assert!(g.published_report().unwrap().contains("\"gate\""));
}

#[test]
fn env_overrides_are_validated_not_ignored() {
    let env = |pairs: &[(&str, &str)]| {
        let owned: Vec<(String, String)> = pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        move |k: &str| owned.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    };
    let cfg = GovernorConfig::from_env(
        121 * GIB,
        false,
        &env(&[
            ("LELEKA_MEMORY_SOFT_FLOOR_MIB", "19000"),
            ("LELEKA_MEMORY_HARD_FLOOR_MIB", "16000"),
            ("LELEKA_MEMORY_LOCK", "require"),
        ]),
    )
    .unwrap();
    assert_eq!(
        (cfg.policy.soft_floor, cfg.policy.hard_floor, cfg.lock_mode),
        (19000 * MIB, 16000 * MIB, LockMode::Require)
    );
    for bad in [
        &[("LELEKA_MEMORY_SOFT_FLOOR_MIB", "lots")][..],
        &[("LELEKA_MEMORY_LOCK", "maybe")][..],
        &[("LELEKA_MEMORY_CACHE_SHARE_PERCENT", "0")][..],
        &[("LELEKA_MEMORY_HARD_FLOOR_MIB", "9000"), ("LELEKA_MEMORY_SOFT_FLOOR_MIB", "8000")][..],
    ] {
        assert!(GovernorConfig::from_env(121 * GIB, false, &env(bad)).is_err(), "{bad:?}");
    }
    assert!(GovernorConfig::from_env(121 * GIB, false, &|_| None).is_ok());
}

#[test]
fn a_dead_sampler_cannot_leave_the_gate_stuck_closed() {
    let h = live(20);
    let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
    cfg.log = false;
    cfg.sample_interval_ms = 50;
    let g = Governor::new(cfg, h.clone());
    set_avail(&h, 1024);
    g.sample_at(0);
    assert_eq!(g.level(), Level::Reject);
    // the sampler thread is gone (never started here) and the memory is back: the requests themselves drive the monitor
    set_avail(&h, 30 * 1024);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut admitted = false;
    while Instant::now() < deadline {
        if g.admit(&SHAPE) == Admission::Admit {
            admitted = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(60));
    }
    assert!(admitted, "a stale reject outlived the sampler");
}

#[test]
#[cfg_attr(miri, ignore = "wall-clock thread timing")]
fn the_sampler_thread_samples_publishes_and_stops_on_drop() {
    let h = live(20);
    let mut cfg = GovernorConfig::new(Policy::for_host(121 * GIB, false));
    cfg.log = false;
    cfg.sample_interval_ms = 50;
    let g = Governor::new(cfg, h.clone());
    let guard = g.spawn_sampler();
    std::thread::sleep(Duration::from_millis(300));
    assert!(g.report()["counters"]["samples"].as_u64().unwrap() >= 2);
    set_avail(&h, 1024);
    let deadline = Instant::now() + Duration::from_secs(5);
    while g.level() != Level::Reject && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(g.level(), Level::Reject, "the sampler thread must notice the drop on its own");
    drop(guard);
    let n = g.report()["counters"]["samples"].as_u64().unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(g.report()["counters"]["samples"].as_u64().unwrap(), n, "no sampling after drop");
}
