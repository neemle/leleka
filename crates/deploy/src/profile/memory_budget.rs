//! The memory budget of a profile: validation, engine arguments, environment and the prefix-cache cap.

use super::*;

const SHARE_ENV: &str = "LELEKA_MEMORY_CACHE_SHARE_PERCENT";
const RETENTION_ENV: &str = "LELEKA_PREFIX_RETENTION_S";
const HEAL_ENV: &str = "LELEKA_MEMORY_HEAL";
const RESIDENT_ENV: &str = "LELEKA_ORIGINAL_SERVE_RESIDENT_BUDGET_GIB";

impl MemoryBudget {
    pub fn validate(&self) -> Result<(), String> {
        self.validate_prefix_cache()?;
        if let (Some(soft), Some(hard)) = (self.soft_floor_mib, self.hard_floor_mib)
            && hard >= soft
        {
            return Err("memory.hard_floor_mib must be below memory.soft_floor_mib".into());
        }
        if let Some(percent) = self.cache_share_percent
            && !(1..=100).contains(&percent)
        {
            return Err("memory.cache_share_percent must be 1..=100".into());
        }
        if let Some(lock) = &self.lock
            && !matches!(lock.as_str(), "off" | "try" | "require")
        {
            return Err("memory.lock must be off, try or require".into());
        }
        Ok(())
    }

    fn validate_prefix_cache(&self) -> Result<(), String> {
        if let Some(value) = &self.prefix_cache_mib
            && value != "auto"
            && value.parse::<u64>().ok().is_none_or(|mib| mib > (1 << 30))
        {
            return Err("memory.prefix_cache_mib must be \"auto\", \"0\" or a size in MiB".into());
        }
        if let Some(tail) = &self.prefix_cache_tail
            && !matches!(tail.as_str(), "off" | "prompt" | "reply")
        {
            return Err("memory.prefix_cache_tail must be off, prompt or reply".into());
        }
        if let Some(block) = self.prefix_cache_block
            && (block % 256 != 0 || block > 8192)
        {
            return Err(
                "memory.prefix_cache_block must be a multiple of 256, at most 8192 \
                        (0 = the prefill chunk)"
                    .into(),
            );
        }
        Ok(())
    }

    /// The engine arguments this section adds.
    pub fn args(&self) -> Vec<String> {
        let mut args = Vec::new();
        if let Some(value) = &self.prefix_cache_mib {
            args.extend(["--prefix-cache-mib".to_owned(), value.clone()]);
        }
        if let Some(tail) = &self.prefix_cache_tail {
            args.extend(["--prefix-cache-tail".to_owned(), tail.clone()]);
        }
        if let Some(block) = self.prefix_cache_block
            && self.prefix_cache_on()
        {
            args.extend(["--prefix-cache-block".to_owned(), block.to_string()]);
        }
        args
    }

    /// The explicit MiB cap of the prefix cache: `Some(n)` for a number above zero, `None` for `auto`, off or unset. An `auto` cache
    /// is sized from the memory that is free when the stack opens (75 % of it, ceiling 96 GiB), so it grows whenever RAM is freed
    /// elsewhere; a number never does (`leleka_memory::plan::explicit_prefix_budget`).
    pub fn prefix_cache_cap_mib(&self) -> Option<u64> {
        self.prefix_cache_mib
            .as_deref()?
            .parse::<u64>()
            .ok()
            .filter(|mib| *mib > 0)
    }

    /// The prefix cache is configured and not switched off (`0`).
    pub fn prefix_cache_on(&self) -> bool {
        self.prefix_cache_mib
            .as_deref()
            .is_some_and(|mib| mib != "0")
    }

    /// The engine environment this section adds.
    pub fn env(&self) -> BTreeMap<String, String> {
        fn text<T: ToString>(value: Option<T>) -> Option<String> {
            value.map(|v| v.to_string())
        }
        let mut env = BTreeMap::new();
        let mut put = |key: &str, value: Option<String>| {
            if let Some(value) = value {
                env.insert(key.to_owned(), value);
            }
        };
        put("LELEKA_MEMORY_SOFT_FLOOR_MIB", text(self.soft_floor_mib));
        put("LELEKA_MEMORY_HARD_FLOOR_MIB", text(self.hard_floor_mib));
        put("LELEKA_MEMORY_RESERVE_MIB", text(self.reserve_mib));
        put(SHARE_ENV, text(self.cache_share_percent));
        put("LELEKA_MEMORY_LOCK", self.lock.clone());
        if self.prefix_cache_on() {
            put(RETENTION_ENV, self.retention_seconds());
        }
        put(
            HEAL_ENV,
            self.heal.map(|v| if v { "1" } else { "0" }.to_owned()),
        );
        put(RESIDENT_ENV, text(self.resident_budget_gib));
        env
    }

    fn retention_seconds(&self) -> Option<String> {
        self.prefix_retention_min
            .map(|minutes| minutes.saturating_mul(60).to_string())
    }
}
