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
    /// `RssAnon` / `RssFile` / `RssShmem` of `/proc/self/status`: a leak is an anonymous or shmem slope; file pages are
    /// reclaimable.
    pub rss_anon: u64,
    pub rss_file: u64,
    pub rss_shmem: u64,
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
    pub fn take(src: &(impl ProcSource + ?Sized)) -> Self {
        let f = HostFacts::probe(src);
        Self {
            rss: f.status.vm_rss.unwrap_or(0),
            rss_anon: f.status.rss_anon.unwrap_or(0),
            rss_file: f.status.rss_file.unwrap_or(0),
            rss_shmem: f.status.rss_shmem.unwrap_or(0),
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
        writeln!(
            f,
            "flatness over {} samples after {} warm-up: {}",
            self.samples - self.warmup.min(self.samples),
            self.warmup,
            if self.ok { "FLAT" } else { "GROWING" }
        )?;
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

/// How a series drifted: the means of its first and last quarter; a series too short to judge is not ok. `None` for a
/// device series that is absent (no GPU).
fn drift_of(name: &'static str, values: &[f64], tolerance: u64) -> Option<Drift> {
    if values.is_empty() && name.starts_with("device") {
        return None;
    }
    Some(match quarter_means(values) {
        Some((a, b)) => Drift {
            series: name,
            first_quarter_mean: a,
            last_quarter_mean: b,
            growth: b - a,
            tolerance,
            ok: b - a <= tolerance as f64,
        },
        None => {
            Drift { series: name, first_quarter_mean: 0.0, last_quarter_mean: 0.0, growth: 0.0, tolerance, ok: false }
        }
    })
}

/// The drift of one measured quantity (`get` reads it from a census) over the post-warm-up samples.
fn series_drift(
    tail: &[Census],
    name: &'static str,
    get: impl Fn(&Census) -> Option<f64>,
    tolerance: u64,
) -> Option<Drift> {
    let values: Vec<f64> = tail.iter().filter_map(get).collect();
    drift_of(name, &values, tolerance)
}

/// Judge a series of censuses taken between requests. Fewer than 8 post-warm-up samples is not a judgement: not ok.
pub fn check_flat(series: &[Census], warmup: usize, tol: &Tolerances) -> FlatReport {
    let tail = series.get(warmup..).unwrap_or(&[]);
    let drifts: Vec<Drift> = [
        series_drift(tail, "rss", |c| Some(c.rss as f64), tol.rss),
        series_drift(tail, "swap", |c| Some(c.swap as f64), tol.swap),
        series_drift(tail, "pinned", |c| Some(c.pinned as f64), tol.pinned),
        series_drift(tail, "locked", |c| Some(c.locked as f64), tol.locked),
        series_drift(tail, "threads", |c| Some(c.threads as f64), tol.threads),
        series_drift(tail, "fds", |c| Some(c.fds as f64), tol.fds),
        series_drift(tail, "device", |c| c.device_used.map(|v| v as f64), tol.device),
        series_drift(tail, "device_acct", |c| c.device_accounted.map(|v| v as f64), tol.device),
    ]
    .into_iter()
    .flatten()
    .collect();
    let ok = drifts.iter().all(|d| d.ok);
    FlatReport { samples: series.len(), warmup, drifts, ok }
}

/// An ordinary-least-squares line through `(x, y)` with its 95% confidence interval, and the Theil-Sen slope (the
/// median of the pairwise slopes: robust against the steps a cache filling or a request in flight puts into a memory
/// series).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SlopeFit {
    pub n: usize,
    pub slope: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub theil_sen: f64,
    /// R squared of the OLS line.
    pub r2: f64,
}

impl SlopeFit {
    /// The interval contains zero: no growth is distinguishable from none.
    pub fn includes_zero(&self) -> bool {
        self.ci95_low <= 0.0 && self.ci95_high >= 0.0
    }
}

/// The Theil-Sen slope: the median of the pairwise slopes (robust against steps in the series).
fn theil_sen(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            let dx = points[j].0 - points[i].0;
            if dx != 0.0 {
                slopes.push((points[j].1 - points[i].1) / dx);
            }
        }
    }
    slopes.sort_by(f64::total_cmp);
    slopes.get(slopes.len() / 2).copied().unwrap_or(0.0)
}

/// Fit `y` against `x`; `None` with fewer than 8 points or no spread in `x`. The interval uses the normal quantile 1.96
/// (n is in the hundreds) and treats samples as independent, which a slowly drifting series is not: read it as a lower
/// bound of the uncertainty and look at `theil_sen` next to it.
pub fn fit_slope(points: &[(f64, f64)]) -> Option<SlopeFit> {
    let n = points.len();
    if n < 8 {
        return None;
    }
    let nf = n as f64;
    let (mx, my) = (points.iter().map(|p| p.0).sum::<f64>() / nf, points.iter().map(|p| p.1).sum::<f64>() / nf);
    let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let sse: f64 = points.iter().map(|p| (p.1 - intercept - slope * p.0).powi(2)).sum();
    let syy: f64 = points.iter().map(|p| (p.1 - my).powi(2)).sum();
    let se = (sse / (nf - 2.0) / sxx).sqrt();
    Some(SlopeFit {
        n,
        slope,
        ci95_low: slope - 1.96 * se,
        ci95_high: slope + 1.96 * se,
        theil_sen: theil_sen(points),
        r2: if syy > 0.0 { 1.0 - sse / syy } else { 0.0 },
    })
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
        let s = series(120, |i| Census {
            rss: (60 << 30) + (i.min(20) as u64) * (200 << 20) + (i.saturating_sub(20) as u64) * (4 << 20),
            ..base()
        });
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
    fn the_slope_fit_finds_a_leak_and_a_plateau() {
        // 4 KiB per request leaking, with deterministic noise
        let leak: Vec<(f64, f64)> =
            (0..400).map(|i| (i as f64, 1e9 + 4096.0 * i as f64 + ((i * 7919) % 2000) as f64 * 1024.0)).collect();
        let fit = fit_slope(&leak).unwrap();
        assert!((fit.slope - 4096.0).abs() < 4096.0 * 0.2, "{fit:?}");
        assert!(!fit.includes_zero() || fit.ci95_low < 4096.0, "{fit:?}");
        assert!((fit.theil_sen - 4096.0).abs() < 4096.0 * 0.2, "{fit:?}");
        let flat: Vec<(f64, f64)> = (0..400).map(|i| (i as f64, 1e9 + ((i * 7919) % 2000) as f64 * 1024.0)).collect();
        let fit = fit_slope(&flat).unwrap();
        assert!(fit.includes_zero() || fit.slope.abs() < 300.0, "{fit:?}");
        assert!(fit.theil_sen.abs() < 300.0, "{fit:?}");
        assert!(fit_slope(&flat[..5]).is_none());
        assert!(fit_slope(&vec![(1.0, 2.0); 20]).is_none(), "no spread in x");
    }

    #[test]
    fn too_few_samples_is_not_a_pass() {
        let r = check_flat(&series(12, |_| base()), 10, &Tolerances::default());
        assert!(!r.ok);
        assert!(!check_flat(&[], 0, &Tolerances::default()).ok);
    }
}
