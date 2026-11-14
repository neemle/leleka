//! An operator switch read once from one environment variable, with the rule that turns its text into a flag.
//!
//! Many tuning and diagnostic switches of the CUDA stack are "on", "off" or "on unless `0`". Each used to carry its own
//! `static ON: OnceLock<bool>` and its own comparison. [`EnvSwitch`] names the variable and the [`rules`] in one place,
//! caches the answer on the first [`EnvSwitch::get`] (a hot path pays one atomic load afterwards, never an environment
//! read), and can be judged without touching the process environment through [`EnvSwitch::decide`].
//!
//! This file is the one place of the model crate where a variable is read and a value is cached for the process life;
//! both are listed in `architecture.json` `exceptions`.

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

/// One switch: the variable, its rule, and the answer cached on the first read.
pub struct EnvSwitch {
    name: &'static str,
    rule: Rule,
    answer: OnceLock<bool>,
}

impl EnvSwitch {
    /// A switch over the variable `name`; nothing is read until the first [`Self::get`].
    pub const fn new(name: &'static str, rule: Rule) -> Self {
        Self { name, rule, answer: OnceLock::new() }
    }

    /// The name of the variable.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The position of the switch: the environment is read on the first call only.
    #[inline]
    pub fn get(&self) -> bool {
        *self.answer.get_or_init(|| (self.rule)(std::env::var_os(self.name).as_deref()))
    }

    /// What the rule says for a given value, without reading the environment or the cache.
    pub fn decide(&self, value: Option<&OsStr>) -> bool {
        (self.rule)(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{EnvSwitch, rules};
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
}
