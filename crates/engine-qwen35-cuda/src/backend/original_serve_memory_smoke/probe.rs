//! Model-free probe of the sealed KAR memfd under the governor's residency guard.
use super::{Governor, InheritedKarArchive, MemoryServices, env, guard, number, required_path};

/// One second of the probe: the memfd's swapped bytes, the cost of looking, and the swap counters since the last.
fn probe_second(memory: &MemoryServices, governor: &Governor, t: u64, last_in: &mut Option<(u64, u64)>) {
    let before = std::time::Instant::now();
    let swapped = governor.residency_tick();
    let facts = governor.probe();
    let (swp_in, swp_out) = (facts.pswpin.unwrap_or(0), facts.pswpout.unwrap_or(0));
    let delta = last_in.map(|(i, o)| (swp_in - i, swp_out - o));
    *last_in = Some((swp_in, swp_out));
    eprintln!(
        "PROBE t={t} memfd_swapped_mib={} smaps_ms={:.0} avail_mib={} shmem_mib={} swap_used_mib={} \
         pswpin_pswpout_delta={delta:?}",
        swapped >> 20,
        before.elapsed().as_secs_f64() * 1e3,
        facts.effective_available().unwrap_or(0) >> 20,
        facts.meminfo.shmem.unwrap_or(0) >> 20,
        (facts.meminfo.swap_total.unwrap_or(0) - facts.meminfo.swap_free.unwrap_or(0)) >> 20,
    );
    guard(memory, number("LELEKA_MEM_ABORT_GIB", 15) as u64, "probe");
    std::thread::sleep(std::time::Duration::from_secs(1));
}
pub(super) fn run() {
    assert!(env::var("LELEKA_MEM_SMOKE").is_ok_and(|v| v == "yes"), "explicit memory smoke opt-in required");
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    let inherited = InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed");
    let memory = MemoryServices::new();
    let governor = crate::memory_governor::install(&memory, false, &crate::settings::Settings::from_environment())
        .expect("governor");
    let started = std::time::Instant::now();
    let report = crate::memory_governor::guard_archive(&governor, &inherited);
    eprintln!(
        "PROBE guard result: {:?} in {:.1} s",
        report.as_ref().map(|_| "ok").map_err(|e| e.message.clone()),
        started.elapsed().as_secs_f64()
    );
    let secs = number("LELEKA_MEM_PROBE_SECS", 60);
    let mut last_in = None;
    for t in 0..secs {
        probe_second(&memory, &governor, t as u64, &mut last_in);
    }
    eprintln!("PROBE report {}", crate::memory_governor::report(&memory).unwrap_or_default());
}
