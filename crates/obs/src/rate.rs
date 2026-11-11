//! Per-event token buckets: a burst is logged, a flood is sampled, and the line after a gap says how many were dropped.
//!
//! The root disk of the 5090 server stalls under sustained small writes, so a loop that fails every few milliseconds
//! must cost a bounded number of bytes per hour, not per second. The limiter keeps one bucket per key (an event name
//! or a call site), at most [`MAX_KEYS`] of them; a key beyond that shares one overflow bucket.
use std::collections::HashMap;
use std::sync::Mutex;

pub const MAX_KEYS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Lines let through back to back.
    pub burst: u32,
    /// Milliseconds to earn one more line once the burst is spent.
    pub refill_ms: u64,
}

impl Policy {
    /// 10 lines, then one per 10 s (at most about 8.6k lines, 1.5 MB, a day per key).
    pub const DEFAULT: Policy = Policy { burst: 10, refill_ms: 10_000 };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Log it; `suppressed` lines of this key were dropped since the last logged one.
    Allow {
        suppressed: u64,
    },
    Drop,
}

struct Bucket {
    tokens: f64,
    last_ms: u64,
    suppressed: u64,
}

#[derive(Default)]
pub struct Limiter {
    buckets: Mutex<HashMap<String, Bucket>>,
}

impl Limiter {
    pub fn new() -> Self {
        Self { buckets: Mutex::new(HashMap::new()) }
    }

    pub fn check(&self, key: &str, policy: Policy, now_ms: u64) -> Verdict {
        let Ok(mut buckets) = self.buckets.lock() else { return Verdict::Allow { suppressed: 0 } };
        let key = if buckets.contains_key(key) || buckets.len() < MAX_KEYS { key } else { "(other)" };
        let bucket = buckets.entry(key.to_owned()).or_insert(Bucket {
            tokens: f64::from(policy.burst),
            last_ms: now_ms,
            suppressed: 0,
        });
        let earned = now_ms.saturating_sub(bucket.last_ms) as f64 / policy.refill_ms.max(1) as f64;
        bucket.tokens = (bucket.tokens + earned).min(f64::from(policy.burst));
        bucket.last_ms = now_ms;
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            Verdict::Allow { suppressed: std::mem::take(&mut bucket.suppressed) }
        } else {
            bucket.suppressed += 1;
            Verdict::Drop
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: Policy = Policy { burst: 3, refill_ms: 1000 };

    #[test]
    fn a_burst_passes_then_the_flood_is_dropped_and_counted() {
        let limiter = Limiter::new();
        let mut allowed = 0;
        for i in 0..1000 {
            if matches!(limiter.check("engine-lost", P, 1_000 + i), Verdict::Allow { .. }) {
                allowed += 1;
            }
        }
        // 3 from the burst; about one more per second over the following second
        assert!((3..=5).contains(&allowed), "{allowed}");
        // after a quiet spell the next line reports what was dropped
        match limiter.check("engine-lost", P, 60_000) {
            Verdict::Allow { suppressed } => assert!(suppressed >= 990, "{suppressed}"),
            Verdict::Drop => panic!("a refilled bucket must allow"),
        }
    }

    #[test]
    fn keys_do_not_share_budgets_and_the_key_table_is_bounded() {
        let limiter = Limiter::new();
        for _ in 0..3 {
            assert_eq!(limiter.check("a", P, 0), Verdict::Allow { suppressed: 0 });
        }
        assert_eq!(limiter.check("a", P, 0), Verdict::Drop);
        assert_eq!(limiter.check("b", P, 0), Verdict::Allow { suppressed: 0 });
        for n in 0..(MAX_KEYS * 2) {
            let _ = limiter.check(&format!("k{n}"), P, 0);
        }
        assert!(limiter.buckets.lock().unwrap().len() <= MAX_KEYS + 1);
    }

    #[test]
    fn a_sustained_flood_costs_a_bounded_number_of_lines() {
        // one failure every 5 ms for an hour of simulated time, default policy
        let limiter = Limiter::new();
        let mut allowed = 0u64;
        let mut t = 0u64;
        while t < 3_600_000 {
            if matches!(limiter.check("loop", Policy::DEFAULT, t), Verdict::Allow { .. }) {
                allowed += 1;
            }
            t += 5;
        }
        // burst 10 + one per 10 s for 3600 s = 370 lines instead of 720 000
        assert!(allowed <= 400, "{allowed}");
    }
}
