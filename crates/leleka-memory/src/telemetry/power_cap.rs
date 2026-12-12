//! A GPU held far below its normal power limit decodes several times slower (seen on a laptop: 30 W instead of about
//! 140 W). Detect it from the limits the driver reports and say so once per episode. The limit is never changed.

use super::{GpuSample, with_state};
use leleka_obs::{Level, V};
use serde::Serialize;

/// Below this share of the normal limit the card counts as capped: low enough that a laptop's lower power modes (80 of
/// 150 W) do not, high enough that the 30 W seen on the same card does.
const CAPPED_BELOW: f64 = 0.4;

/// The board's power limits in watts, as far as the driver reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct PowerLimits {
    /// The limit the driver enforces now.
    pub enforced_w: Option<f64>,
    pub default_w: Option<f64>,
    pub max_w: Option<f64>,
}

impl PowerLimits {
    /// The limit the card normally runs at: its default, else (some laptop GPUs report none) its maximum.
    fn normal_w(&self) -> Option<f64> {
        self.default_w.or(self.max_w).filter(|watts| *watts > 0.0)
    }

    /// `None` when the driver does not report enough to tell.
    fn capped(&self) -> Option<bool> {
        Some(self.enforced_w? < self.normal_w()? * CAPPED_BELOW)
    }
}

/// Whether the capped episode that is running was already reported.
#[derive(Debug, Default)]
pub(super) struct CapEpisode {
    reported: bool,
}

impl CapEpisode {
    /// `true` at the first capped sample of an episode. A sample that cannot tell changes nothing.
    fn starts_with(&mut self, capped: Option<bool>) -> bool {
        match capped {
            Some(true) => !std::mem::replace(&mut self.reported, true),
            Some(false) => {
                self.reported = false;
                false
            }
            None => false,
        }
    }
}

/// The sample with its verdict filled in; the first capped sample of an episode is logged.
pub(super) fn watched(mut gpu: GpuSample) -> GpuSample {
    gpu.power_capped = gpu.power_limits.capped();
    let mut starts = false;
    with_state(|state| starts = state.power_cap.starts_with(gpu.power_capped));
    if starts {
        warn(&gpu);
    }
    gpu
}

fn warn(gpu: &GpuSample) {
    let watts = |value: Option<f64>| value.map_or(V::Null, V::Float);
    let mask = gpu.throttle_reasons.map(|mask| (format!("{mask:#x}"), leleka_obs::throttle::throttle_names(mask)));
    let (mask, reasons) = mask.as_ref().map_or(("unknown", "unknown"), |(mask, names)| (mask, names));
    let fields = [
        ("enforced_w", watts(gpu.power_limits.enforced_w)),
        ("normal_w", watts(gpu.power_limits.normal_w())),
        ("temp_c", gpu.temp_c.map_or(V::Null, |degrees| V::UInt(degrees.into()))),
        ("throttle", V::Str(reasons)),
        ("throttle_mask", V::Str(mask)),
        ("note", V::Str("GPU power limit far below normal, decode is slower; Leleka does not change power limits")),
    ];
    leleka_obs::emit(Level::Warn, "engine", "gpu_power_limit_capped", &fields);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(enforced_w: f64, default_w: Option<f64>, max_w: Option<f64>) -> PowerLimits {
        PowerLimits { enforced_w: Some(enforced_w), default_w, max_w }
    }

    #[test]
    fn only_a_limit_far_below_the_normal_one_counts_as_capped() {
        assert_eq!(limits(30.0, Some(80.0), Some(150.0)).capped(), Some(true));
        assert_eq!(limits(30.0, None, Some(150.0)).capped(), Some(true), "no default: the maximum is the measure");
        assert_eq!(limits(80.0, None, Some(150.0)).capped(), Some(false));
        assert_eq!(limits(140.0, Some(80.0), Some(150.0)).capped(), Some(false), "above the default");
        assert_eq!(limits(400.0, Some(575.0), Some(600.0)).capped(), Some(false));
        assert_eq!(limits(30.0, None, None).capped(), None);
        assert_eq!(PowerLimits::default().capped(), None);
    }

    #[test]
    fn an_episode_is_reported_once_until_the_limit_recovers() {
        let mut episode = CapEpisode::default();
        let seen = [Some(false), Some(true), Some(true), None, Some(true), Some(false), Some(true)];
        let reported: Vec<bool> = seen.into_iter().map(|capped| episode.starts_with(capped)).collect();
        assert_eq!(reported, [false, true, false, false, false, false, true]);
    }
}
