//! The last 30 minutes of samples, kept once for the whole process.
//!
//! A socket that joins reads this window and draws the charts full; every later sample is pushed to it as it
//! is taken. The bound is both a window and a count, so the memory the history costs does not grow with how
//! long the service has been up.
use std::{collections::VecDeque, sync::Mutex};

use super::snapshot::Sample;

/// The window the charts show: 30 minutes.
pub const WINDOW_SECS: u64 = 1800;
/// One sample per second.
pub const SAMPLE_SECS: u64 = 1;
/// Samples kept. A sample is a fixed struct, so this bounds the memory the history costs.
pub const MAX_SAMPLES: usize = (WINDOW_SECS / SAMPLE_SECS) as usize + 1;

#[derive(Default)]
pub struct Ring {
    samples: Mutex<VecDeque<Sample>>,
}

/// Is a sample still inside the window seen from `now_ms`?
fn inside(sample: &Sample, now_ms: u64) -> bool {
    now_ms.saturating_sub(sample.at_ms) <= WINDOW_SECS * 1000
}

impl Ring {
    /// Add the newest sample and drop what has left the window.
    pub fn push(&self, sample: Sample) {
        let Ok(mut kept) = self.samples.lock() else {
            return;
        };
        let newest = sample.at_ms;
        kept.push_back(sample);
        while kept.len() > MAX_SAMPLES || !inside(&kept[0], newest) {
            kept.pop_front();
        }
    }

    /// Everything kept, oldest first. What is kept is already bounded by the window and by
    /// [`MAX_SAMPLES`], so a socket that joins is shown all of it.
    pub fn all(&self) -> Vec<Sample> {
        let Ok(kept) = self.samples.lock() else {
            return Vec::new();
        };
        kept.iter().copied().collect()
    }
}
