//! The spellings the process environment is read with. Each helper names one of the expressions the call sites used
//! before `Settings` existed, so a key keeps exactly the meaning it had: a value that is unset or not valid unicode
//! reads as `None`, as `std::env::var(key).ok()` does.
use super::source::EnvSource;

/// `std::env::var(key).is_ok_and(|v| v == want)`.
pub(super) fn equals(env: &impl EnvSource, key: &str, want: &str) -> bool {
    env.get(key).is_some_and(|v| v == want)
}

/// `std::env::var(key).is_ok_and(|v| wants.contains(&v.as_str()))`.
pub(super) fn one_of(env: &impl EnvSource, key: &str, wants: &[&str]) -> bool {
    env.get(key).is_some_and(|v| wants.contains(&v.as_str()))
}

/// `std::env::var(key).map_or(true, |v| v != "0")`: on unless the value is exactly `0`.
pub(super) fn on_unless_zero(env: &impl EnvSource, key: &str) -> bool {
    env.get(key).is_none_or(|v| v != "0")
}

/// `std::env::var(key).ok().and_then(|v| v.trim().parse::<T>().ok())`.
pub(super) fn trimmed_number<T: std::str::FromStr>(env: &impl EnvSource, key: &str) -> Option<T> {
    env.get(key).and_then(|v| v.trim().parse().ok())
}

/// `!std::env::var(key).is_ok_and(|v| v == "off" || v == "0")`: on unless the value is exactly `off` or `0`.
pub(super) fn on_unless_off(env: &impl EnvSource, key: &str) -> bool {
    !one_of(env, key, &["off", "0"])
}

/// `std::env::var(key).is_ok_and(|v| !v.is_empty() && v != "0")`.
pub(super) fn set_and_not_zero(env: &impl EnvSource, key: &str) -> bool {
    env.get(key).is_some_and(|v| !v.is_empty() && v != "0")
}

/// `std::env::var(key).ok().and_then(|v| v.parse::<T>().ok())`: no trimming.
pub(super) fn number<T: std::str::FromStr>(env: &impl EnvSource, key: &str) -> Option<T> {
    env.get(key).and_then(|v| v.parse().ok())
}

/// A finite `f64` strictly above zero, parsed without trimming.
pub(super) fn positive_gib(env: &impl EnvSource, key: &str) -> Option<f64> {
    number::<f64>(env, key).filter(|v| v.is_finite() && *v > 0.0)
}

/// `matches!(value, Some(v) if wants.contains(&v))`: the spelling check of a value the caller already read.
pub(crate) fn text_is_one_of(value: Option<&str>, wants: &[&str]) -> bool {
    value.is_some_and(|v| wants.contains(&v))
}

/// [`text_is_one_of`] after trimming the value.
pub(crate) fn trimmed_text_is_one_of(value: Option<&str>, wants: &[&str]) -> bool {
    text_is_one_of(value.map(str::trim), wants)
}
