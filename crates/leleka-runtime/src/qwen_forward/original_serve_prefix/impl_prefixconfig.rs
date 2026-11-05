//! Moved out of the parent module by STRA-338: impl PrefixConfig, fn admission_reading, fn wall_ms, fn lcp.

#[allow(unused_imports)]
use super::*;

impl PrefixConfig {
    pub(crate) fn auto() -> Self {
        Self {
            budget: PrefixBudget::Auto,
            tail: TailMode::Off,
            block_tokens: 0,
            max_nodes: 1024,
            memory_floor: 3 << 30,
            policy: {
                // LELEKA_PREFIX_RETENTION_S: session retention in seconds (default 3600 = 60 minutes; 0 = no time limit); a
                // diagnostic knob so the expiry path can be exercised in minutes
                let mut policy = PolicyParams::default();
                if let Some(seconds) = std::env::var("LELEKA_PREFIX_RETENTION_S").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
                    policy.retention_ms = seconds.saturating_mul(1000);
                }
                policy
            },
            laptop: false,
        }
    }
    pub(crate) fn validate(&self, capacity: usize) -> Result<(), Error> {
        let block = self.resolved_block(capacity);
        if block % 256 != 0 || block == 0 || block > capacity || self.max_nodes == 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    pub(crate) fn resolved_block(&self, capacity: usize) -> usize {
        if self.block_tokens == 0 { capacity } else { self.block_tokens }
    }
    /// Budget in bytes for the host memory available now; 0 = off.
    pub(crate) fn resolve_budget(&self, mem_available: Option<u64>) -> u64 {
        match self.budget {
            PrefixBudget::Off => 0,
            PrefixBudget::Bytes(bytes) => bytes,
            PrefixBudget::Auto if self.laptop => budget::AutoBudget::laptop(mem_available).bytes(),
            PrefixBudget::Auto => budget::AutoBudget::server(mem_available).bytes(),
        }
    }
}

/// The available memory a checkpoint of `additional` bytes is judged against. On Windows the engine's touched mapped expert pages sit in its
/// working set and count as used although they are trimmable, and the periodic trim only runs below the soft floor: a host that reads a little
/// above the soft floor and below the admit floor (soft + reserve) refused every checkpoint (the prompt-end tail of turn 1 of the laptop session,
/// 0.2 GiB, was refused at 8.9 GiB against a floor of 9.2 GiB, and turn 2 re-read 2,753 tokens from the last grid point). So a refusal is
/// re-judged once after the governor hands the trimmable pages back.
pub(super) fn admission_reading(reading: Option<u64>, additional: u64, floor: u64) -> Option<u64> {
    let needed = additional.saturating_add(floor);
    // unknown telemetry stays closed
    let Some(have) = reading else { return None };
    if have >= needed {
        return reading;
    }
    match leleka_memory::Governor::global() {
        Some(governor) => governor.available_after_relief(needed).or(reading),
        None => reading,
    }
}

/// Milliseconds since the first call, on the monotonic clock (the store's wall-time scale for session retention).
pub(super) fn wall_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

pub(super) fn lcp(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}
