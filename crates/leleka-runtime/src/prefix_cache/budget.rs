//! The prefix cache's host-RAM budget (`--prefix-cache-mib`, default auto).
//!
//! The cache lives in ordinary (pageable) host memory next to the pinned K/V image, the resident expert source
//! and the sealed KAR archive. `MemAvailable` already excludes the sealed memfd (it is shmem) and every page the
//! process pinned, so a fraction of what is available when the stack opens is the right ceiling; a second,
//! dynamic guard ([`admit_growth`]) re-checks the live `MemAvailable` before every insertion so a co-tenant
//! that grew in the meantime is respected.

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// What `auto` needs to know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoBudget {
    /// `MemAvailable` right now; `None` (unknown telemetry) disables the cache under `auto`.
    pub mem_available: Option<u64>,
    /// Memory that must stay available for everything else (page cache pressure, the next request's buffers).
    pub floor: u64,
    /// Share of what is left above the floor that the cache may take, in percent.
    pub percent: u64,
    /// Hard ceiling.
    pub cap: u64,
    /// Below this a cache cannot hold even one useful entry and is disabled.
    pub min_useful: u64,
}

impl AutoBudget {
    /// The server profile: keep 16 GiB free, take 60% of the rest, never more than 96 GiB.
    pub const fn server(mem_available: Option<u64>) -> Self {
        Self { mem_available, floor: 16 * GIB, percent: 60, cap: 96 * GIB, min_useful: 512 * MIB }
    }
    /// The laptop profile: keep 6 GiB free, take 50% of the rest, never more than 24 GiB.
    pub const fn laptop(mem_available: Option<u64>) -> Self {
        Self { mem_available, floor: 6 * GIB, percent: 50, cap: 24 * GIB, min_useful: 512 * MIB }
    }
    /// Budget in bytes; `0` = the cache is off.
    pub fn bytes(&self) -> u64 {
        let Some(available) = self.mem_available else { return 0 };
        let free = available.saturating_sub(self.floor);
        let budget = (u128::from(free) * u128::from(self.percent.min(100)) / 100) as u64;
        let budget = budget.min(self.cap) / MIB * MIB;
        if budget < self.min_useful { 0 } else { budget }
    }
}

/// Whether the host can take `additional` more bytes without dropping below `floor` of available memory.
/// Unknown telemetry fails closed (as the conversation cache's admission does).
pub fn admit_growth(mem_available: Option<u64>, additional: u64, floor: u64) -> bool {
    crate::conversation::memory::memory_admit(mem_available, additional, floor)
}

/// Parse the operator value of `--prefix-cache-mib`: `auto`, `off`/`0`, or a size in MiB.
pub fn parse_mib(value: &str) -> Result<Option<u64>, &'static str> {
    match value {
        "auto" => Ok(None),
        "off" | "0" => Ok(Some(0)),
        other => other
            .parse::<u64>()
            .ok()
            .filter(|mib| *mib <= (1 << 30))
            .map(|mib| Some(mib * MIB))
            .ok_or("invalid_prefix_cache_mib"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_takes_a_share_of_what_is_left_above_the_floor() {
        // the 5090 server after the expert source: ~67 GiB available
        let b = AutoBudget::server(Some(67 * GIB)).bytes();
        assert_eq!(b, (51 * GIB) * 60 / 100 / MIB * MIB);
        assert!(b > 30 * GIB && b < 31 * GIB);
        // plenty of memory: capped
        assert_eq!(AutoBudget::server(Some(1000 * GIB)).bytes(), 96 * GIB);
        // the laptop profile with a small machine
        assert_eq!(AutoBudget::laptop(Some(10 * GIB)).bytes(), 2 * GIB);
    }

    #[test]
    fn auto_is_off_when_nothing_useful_fits_or_telemetry_is_missing() {
        assert_eq!(AutoBudget::server(None).bytes(), 0);
        assert_eq!(AutoBudget::server(Some(16 * GIB)).bytes(), 0);
        assert_eq!(AutoBudget::server(Some(16 * GIB + GIB / 2)).bytes(), 0, "300 MiB is below the useful minimum");
        assert_eq!(AutoBudget::laptop(Some(5 * GIB)).bytes(), 0);
    }

    #[test]
    fn the_dynamic_guard_keeps_the_floor_and_fails_closed() {
        assert!(admit_growth(Some(20 * GIB), 4 * GIB, 16 * GIB));
        assert!(!admit_growth(Some(20 * GIB), 5 * GIB, 16 * GIB));
        assert!(!admit_growth(None, 1, 0));
    }

    #[test]
    fn the_operator_value_parses() {
        assert_eq!(parse_mib("auto"), Ok(None));
        assert_eq!(parse_mib("0"), Ok(Some(0)));
        assert_eq!(parse_mib("off"), Ok(Some(0)));
        assert_eq!(parse_mib("2048"), Ok(Some(2048 * MIB)));
        assert!(parse_mib("-1").is_err());
        assert!(parse_mib("lots").is_err());
        assert!(parse_mib("99999999999999").is_err());
    }
}
