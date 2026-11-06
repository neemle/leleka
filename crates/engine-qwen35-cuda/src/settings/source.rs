//! The port the settings read the process configuration through, and its two adapters.
use std::collections::BTreeMap;
use std::ffi::OsString;

/// Where configuration comes from. Production code never calls `std::env` itself: the one adapter that does is
/// [`ProcessEnv`]; tests use [`MapEnv`].
pub(crate) trait EnvSource {
    /// `std::env::var_os(key)`: the raw value, set even when it is not valid unicode.
    fn get_os(&self, key: &str) -> Option<OsString>;

    /// Every variable the source holds whose name starts with one of `prefixes`.
    fn entries_with_prefix(&self, prefixes: &[&str]) -> Vec<(String, OsString)>;

    /// `std::env::var(key).ok()`: the value when it is set and valid unicode.
    fn get(&self, key: &str) -> Option<String> {
        self.get_os(key).and_then(|value| value.into_string().ok())
    }

    /// `std::env::var_os(key).is_some()`.
    fn is_set(&self, key: &str) -> bool {
        self.get_os(key).is_some()
    }
}

/// The real process environment.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn get_os(&self, key: &str) -> Option<OsString> {
        std::env::var_os(key)
    }

    fn entries_with_prefix(&self, prefixes: &[&str]) -> Vec<(String, OsString)> {
        std::env::vars_os()
            .filter_map(|(name, value)| Some((name.into_string().ok()?, value)))
            .filter(|(name, _)| prefixes.iter().any(|prefix| name.starts_with(prefix)))
            .collect()
    }
}

/// An in-memory environment: the captured operator namespace of a [`super::Settings`], and the fixture of tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MapEnv {
    values: BTreeMap<String, OsString>,
}

impl MapEnv {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The same environment with `key` set to `value`.
    #[cfg(test)]
    pub(crate) fn with(mut self, key: &str, value: &str) -> Self {
        self.values.insert(key.to_owned(), OsString::from(value));
        self
    }

    /// The same environment with `key` set to a raw (possibly non-unicode) value.
    pub(crate) fn with_os(mut self, key: &str, value: OsString) -> Self {
        self.values.insert(key.to_owned(), value);
        self
    }

    /// The `key=value` pairs of a table.
    #[cfg(test)]
    pub(crate) fn of(pairs: &[(&str, &str)]) -> Self {
        pairs
            .iter()
            .fold(Self::new(), |env, (key, value)| env.with(key, value))
    }
}

impl EnvSource for MapEnv {
    fn get_os(&self, key: &str) -> Option<OsString> {
        self.values.get(key).cloned()
    }

    fn entries_with_prefix(&self, prefixes: &[&str]) -> Vec<(String, OsString)> {
        self.values
            .iter()
            .filter(|(name, _)| prefixes.iter().any(|prefix| name.starts_with(prefix)))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_env_answers_like_std_env() {
        let env = MapEnv::of(&[("A", "1"), ("B", "")]);
        assert_eq!(env.get("A").as_deref(), Some("1"));
        assert_eq!(env.get("B").as_deref(), Some(""));
        assert_eq!(env.get("C"), None);
        assert!(env.is_set("B") && !env.is_set("C"));
    }

    #[cfg(unix)]
    #[test]
    fn a_non_unicode_value_is_set_but_not_readable_as_text() {
        use std::os::unix::ffi::OsStringExt;
        let env = MapEnv::new().with_os("A", OsString::from_vec(vec![0xff, 0xfe]));
        assert!(env.is_set("A"));
        assert_eq!(env.get("A"), None);
    }

    #[test]
    fn prefix_listing_keeps_only_the_operator_namespace() {
        let env = MapEnv::of(&[("LELEKA_A", "1"), ("STRATA_B", "2"), ("PATH", "/bin")]);
        let names: Vec<String> = env
            .entries_with_prefix(&["LELEKA_", "STRATA_"])
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["LELEKA_A", "STRATA_B"]);
    }
}
