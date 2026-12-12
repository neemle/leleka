//! Why an NVIDIA driver holds the GPU clocks down, named once for the metrics and the log lines.

/// NVML `nvmlClocksThrottleReason*` bits that cost speed.
pub const THROTTLE_REASONS: [(u64, &str); 5] =
    [(0x4, "sw_power_cap"), (0x8, "hw_slowdown"), (0x20, "sw_thermal"), (0x40, "hw_thermal"), (0x80, "hw_power_brake")];

/// The names of the reasons set in `mask` that cost speed, joined by `,`; `none` when there is none.
pub fn throttle_names(mask: u64) -> String {
    let names: Vec<&str> = THROTTLE_REASONS.iter().filter(|(bit, _)| mask & bit != 0).map(|(_, name)| *name).collect();
    if names.is_empty() { "none".into() } else { names.join(",") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reasons_that_cost_speed_are_named_and_the_idle_bit_is_not() {
        assert_eq!(throttle_names(0x24), "sw_power_cap,sw_thermal");
        assert_eq!(throttle_names(0x1), "none");
    }
}
