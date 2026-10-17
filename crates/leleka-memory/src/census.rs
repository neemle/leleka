//! The process census and the "flat after warm-up" check of the soak tests: RSS, swap, pinned and locked bytes,
//! threads, file descriptors and (when the runtime supplies it) device memory, sampled between requests.
//!
//! Growth is judged between the mean of the first and of the last quarter of the post-warm-up samples, so one noisy
//! reading (a request in flight, a freed block not yet returned to the OS) does not fail a run, while a leak of a few
//! kilobytes per request over hundreds of requests does.

use crate::host::{HostFacts, ProcSource};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Census {
    pub rss: u64,
    pub swap: u64,
    pub pinned: u64,
    pub locked: u64,
    pub threads: u64,
    pub fds: u64,
    pub available: u64,
    pub shmem: u64,
    /// Used VRAM as the driver reports it (`total - free`), if known.
    pub device_used: Option<u64>,
    /// Bytes the context accounts as allocated, if known.
    pub device_accounted: Option<u64>,
}

impl Census {
    pub fn take(src: &dyn ProcSource) -> Self {
        let f = HostFacts::probe(src);
        Self {
            rss: f.status.vm_rss.unwrap_or(0),
            swap: f.status.vm_swap.unwrap_or(0),
            pinned: f.status.vm_pin.unwrap_or(0),
            locked: f.status.vm_lck.unwrap_or(0),
            threads: f.status.threads.unwrap_or(0),
            fds: f.open_fds.unwrap_or(0) as u64,
            available: f.effective_available().unwrap_or(0),
            shmem: f.meminfo.shmem.unwrap_or(0),
            device_used: None,
            device_accounted: None,
        }
    }
    pub fn with_device(mut self, used: u64, accounted: u64) -> Self {
        self.device_used = Some(used);
        self.device_accounted = Some(accounted);
        self
    }
}

/// How much growth after warm-up is tolerated, per series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Tolerances {
    pub rss: u64,
    pub swap: u64,
    pub pinned: u64,
    pub locked: u64,
    pub threads: u64,
    pub fds: u64,
    pub device: u64,
}

impl Default for Tolerances {
    /// RSS may wander by 256 MiB (allocator fragmentation, a cache still filling toward its budget is NOT flat and must
    /// be excluded by the caller's warm-up); pinned, locked, threads, descriptors and device bytes must not grow.
    fn default() -> Self {
        Self { rss: 256 << 20, swap: 64 << 20, pinned: 0, locked: 0, threads: 0, fds: 2, device: 64 << 20 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Drift {
    pub series: &'static str,
    pub first_quarter_mean: f64,
    pub last_quarter_mean: f64,
    pub growth: f64,
    pub tolerance: u64,
    pub ok: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FlatReport {
    pub samples: usize,
    pub warmup: usize,
    pub drifts: Vec<Drift>,
    pub ok: bool,
}

impl std::fmt::Display for FlatReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "flatness over {} samples after {} warm-up: {}", self.samples - self.warmup.min(self.samples), self.warmup, if self.ok { "FLAT" } else { "GROWING" })?;
        for d in &self.drifts {
            writeln!(
                f,
                "  {:<9} first-quarter {:>16.0} last-quarter {:>16.0} growth {:>14.0} (tolerance {}) {}",
                d.series,
                d.first_quarter_mean,
                d.last_quarter_mean,
                d.growth,
                d.tolerance,
                if d.ok { "ok" } else { "GROWTH" }
            )?;
        }
        Ok(())
    }
}

fn quarter_means(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 8 {
        return None;
    }
    let q = values.len() / 4;
    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    Some((mean(&values[..q]), mean(&values[values.len() - q..])))
}

/// Judge a series of censuses taken between requests. Fewer than 8 post-warm-up samples is not a judgement: not ok.
pub fn check_flat(series: &[Census], warmup: usize, tol: &Tolerances) -> FlatReport {
    let tail = series.get(warmup..).unwrap_or(&[]);
    let mut drifts = Vec::new();
    let mut add = |name: &'static str, get: &dyn Fn(&Census) -> Option<f64>, tolerance: u64| {
        let values: Vec<f64> = tail.iter().filter_map(get).collect();
        if values.is_empty() && name.starts_with("device") {
            return;
        }
        let drift = match quarter_means(&values) {
            Some((a, b)) => Drift { series: name, first_quarter_mean: a, last_quarter_mean: b, growth: b - a, tolerance, ok: b - a <= tolerance as f64 },
            None => Drift { series: name, first_quarter_mean: 0.0, last_quarter_mean: 0.0, growth: 0.0, tolerance, ok: false },
        };
        drifts.push(drift);
    };
    add("rss", &|c| Some(c.rss as f64), tol.rss);
    add("swap", &|c| Some(c.swap as f64), tol.swap);
    add("pinned", &|c| Some(c.pinned as f64), tol.pinned);
    add("locked", &|c| Some(c.locked as f64), tol.locked);
    add("threads", &|c| Some(c.threads as f64), tol.threads);
    add("fds", &|c| Some(c.fds as f64), tol.fds);
    add("device", &|c| c.device_used.map(|v| v as f64), tol.device);
    add("device_acct", &|c| c.device_accounted.map(|v| v as f64), tol.device);
    let ok = drifts.iter().all(|d| d.ok);
    FlatReport { samples: series.len(), warmup, drifts, ok }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize, f: impl Fn(usize) -> Census) -> Vec<Census> {
        (0..n).map(f).collect()
    }
    fn base() -> Census {
        Census { rss: 60 << 30, pinned: 50 << 30, threads: 41, fds: 30, ..Census::default() }
    }

    #[test]
    fn a_flat_run_after_warmup_passes_even_with_noise() {
        let s = series(100, |i| Census { rss: (60 << 30) + (i as u64 * 7919 % 1000) * 1024, ..base() });
        let r = check_flat(&s, 20, &Tolerances::default());
        assert!(r.ok, "{r}");
    }

    #[test]
    fn warmup_growth_is_ignored_but_later_growth_is_caught() {
        // fills a cache for 20 requests, then leaks 1 MiB per request
        let s = series(120, |i| Census { rss: (60 << 30) + (i.min(20) as u64) * (200 << 20) + (i.saturating_sub(20) as u64) * (4 << 20), ..base() });
        let r = check_flat(&s, 20, &Tolerances::default());
        assert!(!r.ok);
        assert!(r.drifts.iter().any(|d| d.series == "rss" && !d.ok), "{r}");
    }

    #[test]
    fn a_leaked_thread_or_descriptor_or_pinned_page_fails() {
        for leak in 0..3 {
            let s = series(80, |i| {
                let mut c = base();
                match leak {
                    0 => c.threads += (i / 10) as u64,
                    1 => c.fds += (i / 4) as u64,
                    _ => c.pinned += (i as u64 / 10) * 4096,
                }
                c
            });
            let r = check_flat(&s, 10, &Tolerances::default());
            assert!(!r.ok, "leak {leak} not caught: {r}");
        }
    }

    #[test]
    fn device_series_are_judged_only_when_present() {
        let s = series(60, |_| base());
        let r = check_flat(&s, 10, &Tolerances::default());
        assert!(r.ok && r.drifts.iter().all(|d| !d.series.starts_with("device")));
        let g = series(60, |_| base().with_device(20 << 30, 18 << 30));
        assert!(check_flat(&g, 10, &Tolerances::default()).ok);
        let l = series(60, |i| base().with_device((20 << 30) + (i as u64) * (16 << 20), 18 << 30));
        assert!(!check_flat(&l, 10, &Tolerances::default()).ok);
    }

    #[test]
    fn too_few_samples_is_not_a_pass() {
        let r = check_flat(&series(12, |_| base()), 10, &Tolerances::default());
        assert!(!r.ok);
        assert!(!check_flat(&[], 0, &Tolerances::default()).ok);
    }
}
