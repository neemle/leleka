//! Half-life decay of a hit mass or prior with age, shared by the store's value estimate.


pub(super) fn decayed(value: f64, age: u64, half_life: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value * 0.5f64.powf(age as f64 / half_life) }
}
