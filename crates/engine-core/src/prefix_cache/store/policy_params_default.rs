//! Methods of `Candidate`: `key`, `blocks`. Implements `Default for PolicyParams`.
//! Split out of `store` to keep its files under the line limit.

use super::{Candidate, PolicyParams};

impl Default for PolicyParams {
    fn default() -> Self {
        Self {
            frontier_prior: 0.5,
            interior_prior: 0.03,
            hit_gain: 1.0,
            shared_weight: 3.0,
            continuation_weight: 0.0,
            half_life: 256.0,
            retention_ms: 60 * 60 * 1000,
            recency_floor: 0.1,
        }
    }
}
impl Candidate {
    pub fn key(&self) -> u64 {
        self.key
    }
    /// Blocks the node covers.
    pub fn blocks(&self) -> usize {
        self.path.len()
    }
}
