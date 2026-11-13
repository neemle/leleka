//! Functions: `decayed`.
//! Split out of `store` to keep its files under the line limit.


pub(super) fn decayed(value: f64, age: u64, half_life: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value * 0.5f64.powf(age as f64 / half_life) }
}
