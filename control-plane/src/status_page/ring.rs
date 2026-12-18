//! The last 30 minutes of samples, kept once for the whole process, and the slower series kept beside them.
//!
//! A socket that joins reads this window and draws the charts full; every later sample is pushed to it as it
//! is taken. The bound is both a window and a count, so the memory the history costs does not grow with how
//! long the service has been up.
use std::{collections::VecDeque, sync::Mutex};

use super::snapshot::Sample;
use serde::Serialize;

/// The window the charts show: 30 minutes.
pub const WINDOW_SECS: u64 = 1800;
/// One sample per second.
pub const SAMPLE_SECS: u64 = 1;
/// Samples kept. A sample is a fixed struct, so this bounds the memory the history costs.
pub const MAX_SAMPLES: usize = (WINDOW_SECS / SAMPLE_SECS) as usize + 1;

/// The step of the per-core heat strip: coarser than a second on purpose, because a row is one byte per core
/// and the strip is 30 minutes long.
pub const CORE_STEP_SECS: u64 = 5;
/// Rows of the strip kept: the same 30 minutes at the coarser step.
pub const MAX_CORE_ROWS: usize = (WINDOW_SECS / CORE_STEP_SECS) as usize + 1;
/// Cores the strip draws. A machine with more shows the first this many.
pub const MAX_CORES: usize = 64;

#[derive(Default)]
pub struct Ring {
    samples: Mutex<VecDeque<Sample>>,
}

/// Is a sample still inside the window seen from `now_ms`?
fn inside(sample: &Sample, now_ms: u64) -> bool {
    now_ms.saturating_sub(sample.at_ms) <= WINDOW_SECS * 1_000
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

/// One row of the heat strip: the moment it was read and how busy each core was, 0..=100 percent.
#[derive(Clone, Debug, Serialize)]
pub struct CoreRow {
    pub at_ms: u64,
    pub load: Vec<u8>,
}

#[derive(Default)]
pub struct Cores {
    rows: Mutex<VecDeque<CoreRow>>,
}

impl Cores {
    /// Add the newest row and drop what has left the window or the bound.
    pub fn push(&self, at_ms: u64, load: &[u8]) {
        let mut load: Vec<u8> = load.iter().copied().take(MAX_CORES).collect();
        load.truncate(MAX_CORES);
        let Ok(mut kept) = self.rows.lock() else {
            return;
        };
        kept.push_back(CoreRow { at_ms, load });
        while kept.len() > MAX_CORE_ROWS || at_ms.saturating_sub(kept[0].at_ms) > WINDOW_SECS * 1_000 {
            kept.pop_front();
        }
    }

    /// Everything kept, oldest first.
    pub fn all(&self) -> Vec<CoreRow> {
        let Ok(kept) = self.rows.lock() else {
            return Vec::new();
        };
        kept.iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_at(at_ms: u64) -> Sample {
        Sample { at_ms, ..Sample::default() }
    }

    /// The sample ring keeps the window and no more, whatever the cadence of the pushes.
    #[test]
    fn the_sample_ring_keeps_the_window_and_no_more() {
        let ring = Ring::default();
        for at in 0..(MAX_SAMPLES as u64 + 50) {
            ring.push(sample_at(at * 1_000));
        }
        assert_eq!(ring.all().len(), MAX_SAMPLES);
        let ring = Ring::default();
        ring.push(sample_at(0));
        ring.push(sample_at((WINDOW_SECS + 5) * 1_000));
        assert_eq!(ring.all().len(), 1);
    }

    /// The heat strip is bounded by the same window at its own step, and by the core count of each row.
    #[test]
    fn the_core_ring_keeps_the_window_and_no_more() {
        let cores = Cores::default();
        for at in 0..(MAX_CORE_ROWS as u64 + 40) {
            cores.push(at * CORE_STEP_SECS * 1_000, &[7u8; 96]);
        }
        assert_eq!(cores.all().len(), MAX_CORE_ROWS);
        assert_eq!(cores.all()[0].load.len(), MAX_CORES, "a row never grows past its core count");
        let cores = Cores::default();
        cores.push(0, &[1, 2]);
        cores.push((WINDOW_SECS + 30) * 1_000, &[3, 4]);
        assert_eq!(cores.all().len(), 1);
    }
}
