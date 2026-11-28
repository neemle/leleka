//! The process configuration, read once.
//!
//! Production code does not call `std::env`. The operator namespace (`LELEKA_*`, `STRATA_*`) is captured once from an
//! [`EnvSource`] into a [`Settings`]; the parts that are plain switches and numbers are typed fields of the topic
//! structs, and the parts whose parser reports errors (conversation cache, PLE reader, expert tier, memory governor)
//! read the captured namespace through [`Settings::env`] where they always did. Every field keeps the default, the
//! spelling and the fallback of the call site it replaced; the tests of each topic pin them with a `MapEnv`.
mod decode;
mod diagnostics;
mod kv;
mod memory;
mod parse;
mod serve;
mod source;

#[cfg(test)]
mod capture_tests;
#[cfg(test)]
mod decode_tests;
#[cfg(test)]
mod diagnostics_tests;
#[cfg(test)]
mod kv_tests;
#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod serve_tests;

#[cfg(test)]
pub(crate) use decode::DRAFT_AFTER_COMMIT_ON;
pub(crate) use decode::{DecodeSettings, PleOnChain};
pub(crate) use diagnostics::DiagnosticsSettings;
pub(crate) use kv::KvSettings;
#[cfg(test)]
pub(crate) use kv::{FOOTPRINT_LEGACY_ON, PROMPT_EMBED_ALIAS_ON};
pub(crate) use memory::{CpuPoolSettings, MemorySettings};
#[cfg(test)]
pub(crate) use parse::{text_is_one_of, trimmed_text_is_one_of};
pub(crate) use serve::ServeSettings;
pub(crate) use source::{EnvSource, MapEnv, ProcessEnv};

/// Name prefixes of the variables the engine owns.
const NAMESPACES: [&str; 2] = ["LELEKA_", "STRATA_"];

/// Everything the operator can set, parsed once.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Settings {
    env: MapEnv,
    pub(crate) serve: ServeSettings,
    pub(crate) decode: DecodeSettings,
    pub(crate) memory: MemorySettings,
    pub(crate) kv: KvSettings,
    pub(crate) diagnostics: DiagnosticsSettings,
}

impl Settings {
    /// Capture the operator namespace of `source` and parse every topic from the capture.
    pub(crate) fn from_source(source: &impl EnvSource) -> Self {
        let env = capture(source);
        Self {
            serve: ServeSettings::from_source(&env),
            decode: DecodeSettings::from_source(&env),
            memory: MemorySettings::from_source(&env),
            kv: KvSettings::from_source(&env),
            diagnostics: DiagnosticsSettings::from_source(&env),
            env,
        }
    }

    /// Capture the real process environment: what a composition root does once at start.
    pub(crate) fn from_environment() -> Self {
        Self::from_source(&ProcessEnv)
    }

    /// The captured operator namespace, for the parsers that report errors themselves.
    pub(crate) fn env(&self) -> &MapEnv {
        &self.env
    }
}

fn capture(source: &impl EnvSource) -> MapEnv {
    source
        .entries_with_prefix(&NAMESPACES)
        .into_iter()
        .fold(MapEnv::new(), |env, (name, value)| env.with_os(&name, value))
}

/// The settings of this process: captured from the real environment the first time anything asks, which the engine's
/// load does before it reads a model byte.
pub(crate) fn process() -> &'static Settings {
    static PROCESS: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    PROCESS.get_or_init(|| Settings::from_source(&ProcessEnv))
}
