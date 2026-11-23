//! An operator switch read once from one environment variable, with the rule that turns its text into a flag.
//!
//! Many tuning and diagnostic switches of the CUDA stack are "on", "off" or "on unless `0`". Each used to carry its own
//! `static ON: OnceLock<bool>` and its own comparison. [`EnvSwitch`] names the variable and the [`rules`] in one place,
//! caches the answer on the first [`EnvSwitch::get`] (a hot path pays one atomic load afterwards, never an environment
//! read), and can be judged without touching the process environment through [`EnvSwitch::decide`].
//!
//! This file is the one place of the model crate where a variable is read and a value is cached for the process life;
//! both are listed in `architecture.json` `exceptions`. [`EnvSetting`] carries any typed value (a number, a choice, a
//! tuple) the same way, and [`LazySetting`] a value parsed from several variables by one function.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// A rule: the variable's text (`None` when it is unset) to the switch position.
pub type Rule = fn(Option<&OsStr>) -> bool;

/// The rules the switches of this repository use. The names say what makes the switch "on".
pub mod rules {
    use std::ffi::OsStr;

    /// On when the variable exists, with any value (also empty).
    pub fn is_set(value: Option<&OsStr>) -> bool {
        value.is_some()
    }

    /// On when the variable exists and is not `0`.
    pub fn is_set_and_not_zero(value: Option<&OsStr>) -> bool {
        value.is_some_and(|v| v != "0")
    }

    /// On only for the value `1`.
    pub fn is_one(value: Option<&OsStr>) -> bool {
        value.is_some_and(|v| v == "1")
    }

    /// On when the variable is valid text that is neither empty nor `0`.
    pub fn is_text_not_empty_and_not_zero(value: Option<&OsStr>) -> bool {
        value.and_then(OsStr::to_str).is_some_and(|v| !v.is_empty() && v != "0")
    }

    /// On unless the variable is `0` (a switch that is on by default).
    pub fn is_unset_or_not_zero(value: Option<&OsStr>) -> bool {
        value.is_none_or(|v| v != "0")
    }

    /// On unless the variable is `off` or `0` (a switch that is on by default).
    pub fn is_unset_or_not_off(value: Option<&OsStr>) -> bool {
        value.is_none_or(|v| v != "off" && v != "0")
    }
}

/// One operator setting: the variable, the rule that turns its text into a value, and the value cached on the first
/// read. [`EnvSwitch`] is the setting whose value is a flag.
pub struct EnvSetting<T> {
    name: &'static str,
    rule: fn(Option<&OsStr>) -> T,
    answer: OnceLock<T>,
}

/// One on/off switch: the variable, its [`Rule`], and the answer cached on the first read.
pub type EnvSwitch = EnvSetting<bool>;

impl<T> EnvSetting<T> {
    /// A setting over the variable `name`; nothing is read until the first [`Self::get_ref`].
    pub const fn new(name: &'static str, rule: fn(Option<&OsStr>) -> T) -> Self {
        Self { name, rule, answer: OnceLock::new() }
    }

    /// The name of the variable.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The value of the setting: the environment is read on the first call only.
    #[inline]
    pub fn get_ref(&self) -> &T {
        self.answer.get_or_init(|| (self.rule)(std::env::var_os(self.name).as_deref()))
    }

    /// What the rule says for a given value, without reading the environment or the cache.
    pub fn decide(&self, value: Option<&OsStr>) -> T {
        (self.rule)(value)
    }
}

impl<T: Copy> EnvSetting<T> {
    /// The value of the setting (a hot path pays one atomic load after the first call).
    #[inline]
    pub fn get(&self) -> T {
        *self.get_ref()
    }
}

/// A setting that is parsed from several variables (or from the platform) by one function, run on the first read.
/// The function is the only reader; a hot path pays one atomic load afterwards.
pub struct LazySetting<T> {
    parse: fn() -> T,
    answer: OnceLock<T>,
}

impl<T> LazySetting<T> {
    /// A setting that `parse` computes on the first [`Self::get_ref`].
    pub const fn new(parse: fn() -> T) -> Self {
        Self { parse, answer: OnceLock::new() }
    }

    /// The value of the setting: `parse` runs on the first call only.
    #[inline]
    pub fn get_ref(&self) -> &T {
        self.answer.get_or_init(self.parse)
    }
}

impl<T: Copy> LazySetting<T> {
    /// The value of the setting (a hot path pays one atomic load after the first call).
    #[inline]
    pub fn get(&self) -> T {
        *self.get_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::{EnvSetting, EnvSwitch, LazySetting, rules};
    use std::ffi::OsStr;

    fn os(text: &str) -> Option<&OsStr> {
        Some(OsStr::new(text))
    }

    #[test]
    fn presence_rules_judge_unset_empty_and_zero() {
        assert!(!rules::is_set(None) && rules::is_set(os("")) && rules::is_set(os("0")));
        assert!(!rules::is_set_and_not_zero(None) && !rules::is_set_and_not_zero(os("0")));
        assert!(rules::is_set_and_not_zero(os("1")) && rules::is_set_and_not_zero(os("yes")));
    }

    #[test]
    fn the_one_rule_accepts_only_one() {
        assert!(!rules::is_one(None) && !rules::is_one(os("0")) && !rules::is_one(os("yes")));
        assert!(rules::is_one(os("1")));
    }

    #[test]
    fn default_on_rules_turn_off_only_on_their_words() {
        assert!(rules::is_unset_or_not_zero(None) && !rules::is_unset_or_not_zero(os("0")));
        assert!(rules::is_unset_or_not_zero(os("off")) && rules::is_unset_or_not_zero(os("1")));
        assert!(rules::is_unset_or_not_off(None) && !rules::is_unset_or_not_off(os("off")));
        assert!(!rules::is_unset_or_not_off(os("0")) && rules::is_unset_or_not_off(os("on")));
    }

    #[test]
    fn a_switch_over_an_unset_variable_follows_its_rule_and_keeps_its_answer() {
        static ABSENT_ON: EnvSwitch =
            EnvSwitch::new("LELEKA_TEST_SWITCH_THAT_IS_NEVER_SET", rules::is_unset_or_not_zero);
        static ABSENT_OFF: EnvSwitch = EnvSwitch::new("LELEKA_TEST_SWITCH_THAT_IS_NEVER_SET", rules::is_one);
        assert!(ABSENT_ON.get() && ABSENT_ON.get());
        assert!(!ABSENT_OFF.get());
        assert_eq!(ABSENT_ON.name(), "LELEKA_TEST_SWITCH_THAT_IS_NEVER_SET");
        assert!(!ABSENT_ON.decide(os("0")));
    }

    #[test]
    fn a_typed_setting_parses_its_text_once() {
        fn parse(value: Option<&OsStr>) -> usize {
            value.and_then(OsStr::to_str).and_then(|v| v.trim().parse().ok()).unwrap_or(512)
        }
        static ABSENT: EnvSetting<usize> = EnvSetting::new("LELEKA_TEST_SETTING_THAT_IS_NEVER_SET", parse);
        assert_eq!(ABSENT.get(), 512);
        assert_eq!(*ABSENT.get_ref(), 512);
        assert_eq!(ABSENT.decide(os(" 7 ")), 7);
        assert_eq!(ABSENT.decide(os("seven")), 512);
    }

    #[test]
    fn a_lazy_setting_runs_its_parser_once() {
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn parse() -> u32 {
            CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            41 + 1
        }
        static SETTING: LazySetting<u32> = LazySetting::new(parse);
        assert_eq!((SETTING.get(), SETTING.get(), *SETTING.get_ref()), (42, 42, 42));
        assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
