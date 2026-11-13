//! A/B of the memfd residency guard under real memory pressure, model-free. Run it inside a cgroup v2 with `memory.max`
//! below `memfd + hog` (the harness script `scripts/memory/swap_ab.sh` does that and restricts the damage to the
//! cgroup): a sealed memfd stands in for the 55 GB KAR archive, an anonymous "hog" for the expert bank, and a reader
//! streams a big file through the page cache like the Original did next to the memfd.
//!
//! ```text
//! swap_ab --memfd-mib 6144 --hog-mib 5120 --secs 60 [--reader FILE] [--lock off|try|require] [--heal 0|1]
//! [--hog-release SECS]
//! ```
//! Prints one line per second (`AB t=.. memfd_swapped_mib=.. ...`) and a final `AB-RESULT` line.
#![allow(unsafe_code)]

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use leleka_memory::lock::LockMode;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use leleka_memory::{Governor, GovernorConfig, Policy};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use leleka_memory_os::real_governor;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::sync::Arc;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn main() {
    eprintln!("swap_ab needs 64-bit Linux");
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn num(name: &str, default: u64) -> u64 {
    arg(name).map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a number"))).unwrap_or(default)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn sealed_memfd(bytes: u64) -> OwnedFd {
    // SAFETY: a fresh memfd; the descriptor is owned by the returned OwnedFd and nothing else closes it.
    let raw = unsafe { libc::memfd_create(c"swap-ab-archive".as_ptr(), libc::MFD_ALLOW_SEALING) };
    assert!(raw >= 0, "memfd_create: {}", std::io::Error::last_os_error());
    // SAFETY: `raw` is a valid descriptor returned just above and not owned elsewhere.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    let chunk = vec![0xA5u8; 16 << 20];
    let mut written = 0u64;
    while written < bytes {
        let n = (bytes - written).min(chunk.len() as u64) as usize;
        // SAFETY: `chunk[..n]` is initialized and valid for n bytes; `raw` is open for writing.
        let k = unsafe { libc::write(raw, chunk.as_ptr().cast(), n) };
        assert!(k > 0, "write: {}", std::io::Error::last_os_error());
        written += k as u64;
    }
    // SAFETY: plain fcntl on an owned descriptor.
    let r = unsafe {
        libc::fcntl(
            raw,
            libc::F_ADD_SEALS,
            libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL,
        )
    };
    assert_eq!(r, 0, "seal: {}", std::io::Error::last_os_error());
    fd
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn open_governor(lock: LockMode, heal: bool) -> Governor {
    let mut cfg =
        GovernorConfig::from_env(64 << 30, false, &|k| std::env::var(k).ok()).expect("LELEKA_MEMORY_* overrides");
    cfg.lock_mode = lock;
    cfg.heal = heal;
    cfg.heal_bytes_per_tick = 256 << 20;
    cfg.residency_every_ms = 1000;
    cfg.sample_interval_ms = 500;
    let _ = Policy::for_host(0, false);
    real_governor(cfg)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn spawn_hog(stop: Arc<AtomicBool>, hog_bytes: u64, hog_release: u64) -> std::thread::JoinHandle<u8> {
    std::thread::spawn(move || {
        let born = std::time::Instant::now();
        let mut v = vec![0u8; hog_bytes as usize];
        for i in (0..v.len()).step_by(4096) {
            v[i] = 1;
        }
        // keep the hog hot: touch pages round robin, slowly
        let mut at = 0usize;
        // `--hog-release N`: the pressure goes away after N seconds (the other process exits, the cache is dropped)
        while !stop.load(Ordering::Relaxed) && (hog_release == 0 || born.elapsed().as_secs() < hog_release) {
            for _ in 0..2048 {
                v[at] = v[at].wrapping_add(1);
                at = (at + 4096) % v.len();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        v[0]
    })
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn spawn_reader(path: String, stop: Arc<AtomicBool>, read_bytes: Arc<AtomicU64>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = vec![0u8; 8 << 20];
        while !stop.load(Ordering::Relaxed) {
            let Ok(mut f) = std::fs::File::open(&path) else { return };
            while !stop.load(Ordering::Relaxed) {
                match f.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => {
                        read_bytes.fetch_add(k as u64, Ordering::Relaxed);
                    }
                }
            }
        }
    })
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn print_second(governor: &Governor, t: u64, swapped: u64, read_bytes: &AtomicU64, last: &mut (u64, u64)) {
    let facts = governor.probe();
    let (swp_in, swp_out) = (facts.pswpin.unwrap_or(0), facts.pswpout.unwrap_or(0));
    let own_swap = facts.status.vm_swap.unwrap_or(0);
    println!(
        concat!(
            "AB t={t} memfd_swapped_mib={} own_vmswap_mib={} locked_mib={} pswpin+={} pswpout+={} reader_gib={} ",
            "level={} cgroup_events={:?}"
        ),
        swapped >> 20,
        own_swap >> 20,
        facts.status.vm_lck.unwrap_or(0) >> 20,
        swp_in.saturating_sub(last.0),
        swp_out.saturating_sub(last.1),
        read_bytes.load(Ordering::Relaxed) >> 30,
        governor.level().as_str(),
        facts.cgroup.as_ref().and_then(|c| c.events),
        t = t,
    );
    *last = (swp_in, swp_out);
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn sample_seconds(governor: &Governor, secs: u64, read_bytes: &AtomicU64) -> u64 {
    let mut max_swapped = 0u64;
    let mut last = (0u64, 0u64);
    for t in 0..secs {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let swapped = governor.residency_tick();
        max_swapped = max_swapped.max(swapped);
        print_second(governor, t, swapped, read_bytes, &mut last);
    }
    max_swapped
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn guard_sealed_archive(governor: &Governor, len: u64) -> OwnedFd {
    let fd = sealed_memfd(len);
    let report = governor.guard_archive(fd.as_fd(), len);
    println!("AB guard: {:?}", report.as_ref().map(|r| r.outcome.clone()).map_err(|e| e.to_string()));
    fd
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn print_result(governor: &Governor, (lock, heal): (LockMode, bool), max_swapped: u64) {
    let report = governor.report();
    println!(
        "AB-RESULT lock={lock:?} heal={heal} max_memfd_swapped_mib={} final_memfd_swapped_mib={} heal_bytes_mib={}",
        max_swapped >> 20,
        report["archive"]["residency"]["swapped_bytes"].as_u64().unwrap_or(0) >> 20,
        report["counters"]["heal_bytes"].as_u64().unwrap_or(0) >> 20
    );
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn main() {
    let memfd_mib = num("--memfd-mib", 4096);
    let hog_mib = num("--hog-mib", 3072);
    let secs = num("--secs", 60);
    let lock = LockMode::parse(&arg("--lock").unwrap_or_else(|| "off".into())).expect("--lock off|try|require");
    let heal = num("--heal", 0) != 0;
    let governor = open_governor(lock, heal);

    let _fd = guard_sealed_archive(&governor, memfd_mib << 20);
    let _sampler = governor.spawn_sampler();

    let stop = Arc::new(AtomicBool::new(false));
    let hog_bytes = hog_mib << 20;
    let hog_release = num("--hog-release", 0);
    let hog = spawn_hog(stop.clone(), hog_bytes, hog_release);
    let read_bytes = Arc::new(AtomicU64::new(0));
    let reader = arg("--reader").map(|path| spawn_reader(path, stop.clone(), read_bytes.clone()));

    let max_swapped = sample_seconds(&governor, secs, &read_bytes);
    stop.store(true, Ordering::Relaxed);
    let _ = hog.join();
    if let Some(r) = reader {
        let _ = r.join();
    }
    print_result(&governor, (lock, heal), max_swapped);
}
