//! Moved out of the parent module by STRA-338: impl GovernorConfig, fn published_report, fn lock.

#[allow(unused_imports)]
use super::*;

impl GovernorConfig {
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            sample_interval_ms: 1000,
            lock_mode: LockMode::Try,
            heal: true,
            heal_bytes_per_tick: GIB,
            residency_every_ms: 30_000,
            log: true,
        }
    }

    /// Defaults for the host, then the `LELEKA_MEMORY_*` overrides. An unparsable override is an error naming the variable
    /// (a typo must not silently keep the default of a safety setting).
    pub fn from_env(mem_total: u64, laptop: bool, env: &dyn Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mut cfg = Self::new(Policy::for_host(mem_total, laptop));
        let number = |name: &str| -> Result<Option<u64>, String> {
            match env(name) {
                None => Ok(None),
                Some(v) => v.trim().parse::<u64>().map(Some).map_err(|_| format!("{name}={v:?} is not a number")),
            }
        };
        if let Some(v) = number("LELEKA_MEMORY_SOFT_FLOOR_MIB")? {
            cfg.policy.soft_floor = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_HARD_FLOOR_MIB")? {
            cfg.policy.hard_floor = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_RESERVE_MIB")? {
            cfg.policy.reserve = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_HYSTERESIS_MIB")? {
            cfg.policy.hysteresis = v.saturating_mul(MIB);
        }
        if let Some(v) = number("LELEKA_MEMORY_CACHE_SHARE_PERCENT")? {
            if v == 0 || v > 100 {
                return Err(format!("LELEKA_MEMORY_CACHE_SHARE_PERCENT={v} must be 1..=100"));
            }
            cfg.policy.cache_share_percent = v;
        }
        if let Some(v) = number("LELEKA_MEMORY_SWAPOUT_PAGES_PER_S")? {
            cfg.policy.swapout_pages_per_s_shed = v;
        }
        let float = |name: &str| -> Result<Option<f64>, String> {
            match env(name) {
                None => Ok(None),
                Some(v) => v
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|f| f.is_finite() && *f >= 0.0)
                    .map(Some)
                    .ok_or_else(|| format!("{name}={v:?} is not a non-negative number")),
            }
        };
        if let Some(v) = number("LELEKA_MEMORY_PSI_GUARD_MIB")? {
            cfg.policy.psi_guard_available = v.saturating_mul(MIB);
        }
        if let Some(v) = float("LELEKA_MEMORY_PSI_SOME_SHED")? {
            cfg.policy.psi_some_shed = v;
        }
        if let Some(v) = float("LELEKA_MEMORY_PSI_FULL_REJECT")? {
            cfg.policy.psi_full_reject = v;
        }
        if let Some(v) = number("LELEKA_MEMORY_ENFORCE")? {
            cfg.policy.enforce = v != 0;
        }
        if let Some(v) = number("LELEKA_MEMORY_SAMPLE_MS")? {
            cfg.sample_interval_ms = v.clamp(50, 60_000);
        }
        if let Some(v) = number("LELEKA_MEMORY_HEAL")? {
            cfg.heal = v != 0;
        }
        if let Some(v) = number("LELEKA_MEMORY_RESIDENCY_S")? {
            cfg.residency_every_ms = v.saturating_mul(1000).max(1000);
        }
        if let Some(v) = env("LELEKA_MEMORY_LOCK") {
            cfg.lock_mode = LockMode::parse(v.trim())
                .ok_or_else(|| format!("LELEKA_MEMORY_LOCK={v:?} must be off, try or require"))?;
        }
        if cfg.policy.hard_floor >= cfg.policy.soft_floor {
            return Err(format!(
                "hard floor {} MiB must be below the soft floor {} MiB (LELEKA_MEMORY_HARD_FLOOR_MIB / SOFT_FLOOR_MIB)",
                cfg.policy.hard_floor >> 20,
                cfg.policy.soft_floor >> 20
            ));
        }
        Ok(cfg)
    }
}

/// The last report the sampler published (JSON text), for the status surface.
pub fn published_report() -> Option<String> {
    PUBLISHED.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}
