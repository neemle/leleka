//! Moved out of the parent module by STRA-338: fn decayed.

#[allow(unused_imports)]
use super::*;


pub(super) fn decayed(value: f64, age: u64, half_life: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value * 0.5f64.powf(age as f64 / half_life)
    }
}
