//! Page-cache release after the load (`drop_file_cache`), moved out of `memory_governor` by STRA-338 (size).

use super::{
    BackendError, CacheWish, DeviceSample, Entry, EnvSource, FixedItem, Governor, GovernorConfig, HostFacts, HostProc,
    KarForm, Mutex, OpenStage, PlanInput, SamplerGuard, Settings, Space, VramFacts, When,
};

/// Give back the page cache the load created: the shards were read once to verify and to copy the resident bank, and
/// nothing reads those pages again (the bank is a RAM copy). Left in place they are the cache pressure that pushed the
/// sealed memfd into swap. Clean pages only, `POSIX_FADV_DONTNEED`; best effort.
#[cfg(target_os = "linux")]
pub(crate) fn drop_file_cache(paths: &[&std::path::Path]) {
    let before = HostFacts::probe(&HostProc::default()).meminfo.cached;
    for path in paths {
        if let Ok(file) = std::fs::File::open(path) {
            let _ = rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed);
        }
    }
    let after = HostFacts::probe(&HostProc::default()).meminfo.cached;
    if let (Some(g), Some(b), Some(a)) = (Governor::global(), before, after) {
        g.log(&format!("page cache of the model shards released: {} MiB -> {} MiB cached", b >> 20, a >> 20));
    }
}

/// No `posix_fadvise(DONTNEED)` equivalent is used on Windows; the mapped form (the one Windows serves) never copies
/// the shards.
#[cfg(target_os = "windows")]
pub(crate) fn drop_file_cache(_paths: &[&std::path::Path]) {}
