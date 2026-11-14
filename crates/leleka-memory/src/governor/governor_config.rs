//! Governor configuration: GovernorConfig defaults, the LELEKA_MEMORY_* environment overrides (validated, a typo is an
//! error rather than a silent default) and the Policy floors/PSI overrides; also the published report and lock helpers.

use super::{GIB, GovernorConfig, LockMode, MIB, Mutex, MutexGuard, PUBLISHED, Policy};

/// The `LELEKA_MEMORY_*` overrides over any lookup `Fn(&str) -> Option<String>`.
trait EnvLookup {
    fn var(&self, name: &str) -> Option<String>;

    /// An unsigned override; `None` when unset, an error naming the variable when it is not a number.
    fn number(&self, name: &str) -> Result<Option<u64>, String> {
        match self.var(name) {
            None => Ok(None),
            Some(v) => v.trim().parse::<u64>().map(Some).map_err(|_| format!("{name}={v:?} is not a number")),
        }
    }

    /// A non-negative finite override; `None` when unset.
    fn float(&self, name: &str) -> Result<Option<f64>, String> {
        match self.var(name) {
            None => Ok(None),
            Some(v) => v
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite() && *f >= 0.0)
                .map(Some)
                .ok_or_else(|| format!("{name}={v:?} is not a non-negative number")),
        }
    }

    /// Override `field` with a number of MiB, in bytes.
    fn set_mib(&self, name: &str, field: &mut u64) -> Result<(), String> {
        if let Some(v) = self.number(name)? {
            *field = v.saturating_mul(MIB);
        }
        Ok(())
    }

    /// Override `field` with a number.
    fn set_number(&self, name: &str, field: &mut u64) -> Result<(), String> {
        if let Some(v) = self.number(name)? {
            *field = v;
        }
        Ok(())
    }

    /// Override `field` with a flag (any number but 0 is on).
    fn set_flag(&self, name: &str, field: &mut bool) -> Result<(), String> {
        if let Some(v) = self.number(name)? {
            *field = v != 0;
        }
        Ok(())
    }

    /// Override `field` with a non-negative number.
    fn set_float(&self, name: &str, field: &mut f64) -> Result<(), String> {
        if let Some(v) = self.float(name)? {
            *field = v;
        }
        Ok(())
    }
}

impl<F: Fn(&str) -> Option<String> + ?Sized> EnvLookup for F {
    fn var(&self, name: &str) -> Option<String> {
        self(name)
    }
}

impl Policy {
    /// The floors, the reserve, the cache share and the swap-out limit.
    fn apply_env_floors(&mut self, env: &(impl EnvLookup + ?Sized)) -> Result<(), String> {
        env.set_mib("LELEKA_MEMORY_SOFT_FLOOR_MIB", &mut self.soft_floor)?;
        env.set_mib("LELEKA_MEMORY_HARD_FLOOR_MIB", &mut self.hard_floor)?;
        env.set_mib("LELEKA_MEMORY_RESERVE_MIB", &mut self.reserve)?;
        env.set_mib("LELEKA_MEMORY_HYSTERESIS_MIB", &mut self.hysteresis)?;
        if let Some(v) = env.number("LELEKA_MEMORY_CACHE_SHARE_PERCENT")? {
            if v == 0 || v > 100 {
                return Err(format!("LELEKA_MEMORY_CACHE_SHARE_PERCENT={v} must be 1..=100"));
            }
            self.cache_share_percent = v;
        }
        env.set_number("LELEKA_MEMORY_SWAPOUT_PAGES_PER_S", &mut self.swapout_pages_per_s_shed)
    }

    /// The PSI guard and its two limits, and whether the plan is enforced.
    fn apply_env_psi(&mut self, env: &(impl EnvLookup + ?Sized)) -> Result<(), String> {
        env.set_mib("LELEKA_MEMORY_PSI_GUARD_MIB", &mut self.psi_guard_available)?;
        env.set_float("LELEKA_MEMORY_PSI_SOME_SHED", &mut self.psi_some_shed)?;
        env.set_float("LELEKA_MEMORY_PSI_FULL_REJECT", &mut self.psi_full_reject)?;
        env.set_flag("LELEKA_MEMORY_ENFORCE", &mut self.enforce)
    }
}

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

    /// The sampler, the heal and the lock overrides.
    fn apply_env_runtime(&mut self, env: &(impl EnvLookup + ?Sized)) -> Result<(), String> {
        if let Some(v) = env.number("LELEKA_MEMORY_SAMPLE_MS")? {
            self.sample_interval_ms = v.clamp(50, 60_000);
        }
        env.set_flag("LELEKA_MEMORY_HEAL", &mut self.heal)?;
        if let Some(v) = env.number("LELEKA_MEMORY_RESIDENCY_S")? {
            self.residency_every_ms = v.saturating_mul(1000).max(1000);
        }
        if let Some(v) = env.var("LELEKA_MEMORY_LOCK") {
            self.lock_mode = LockMode::parse(v.trim())
                .ok_or_else(|| format!("LELEKA_MEMORY_LOCK={v:?} must be off, try or require"))?;
        }
        Ok(())
    }

    /// Defaults for the host, then the `LELEKA_MEMORY_*` overrides. An unparsable override is an error naming the
    /// variable (a typo must not silently keep the default of a safety setting).
    pub fn from_env(
        mem_total: u64,
        laptop: bool,
        env: &(impl Fn(&str) -> Option<String> + ?Sized),
    ) -> Result<Self, String> {
        let mut cfg = Self::new(Policy::for_host(mem_total, laptop));
        cfg.policy.apply_env_floors(env)?;
        cfg.policy.apply_env_psi(env)?;
        cfg.apply_env_runtime(env)?;
        if cfg.policy.hard_floor >= cfg.policy.soft_floor {
            return Err(format!(
                "hard floor {} MiB must be below the soft floor {} MiB (LELEKA_MEMORY_HARD_FLOOR_MIB / \
                 SOFT_FLOOR_MIB)",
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
