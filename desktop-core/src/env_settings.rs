//! The only place `strata-desktop-core` and its binaries read the process environment.
//!
//! The readers are live (each call asks the process) and return a parsed value instead of a raw string where the
//! variable has a meaning of its own; a credential is read by the name the command line or the configuration gives,
//! and each caller keeps its own validation and its own error code for a missing or malformed value.
//!
//! * [`credential`]: the secret held in the variable a command line (`--token-env NAME`) or the configuration
//!   (`token_env`) names; used by the node, its proxy, the worker client, the gateway and `leleka-inference`;
//! * [`inherited_variable`]: a variable the managed worker child may inherit from the supervisor's environment;
//! * [`evaluation_selection`], [`public_evaluation_enabled`], [`evaluation_output`], [`evaluation_nonce`]: the explicit
//!   public-fixture evaluation of `leleka-inference` and `leleka-inference-evaluation` (never read by serving);
//! * [`seal_exec_test_hook`]: the launch hook of the `leleka-seal-exec` self-test.

use std::{ffi::OsString, path::PathBuf};

/// The secret held in the environment variable `name`; `None` when it is unset or not valid Unicode.
pub fn credential(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The value of `key` for a child that inherits it; `None` when it is unset.
pub fn inherited_variable(key: &str) -> Option<OsString> {
    std::env::var_os(key)
}

/// What an evaluation selection switch says.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Selection {
    /// Not set.
    Unset,
    /// Exactly `yes`.
    Yes,
    /// Set to anything else: the caller reports its own error code.
    Invalid,
}

/// The state of the evaluation selection switch `name` (`LELEKA_EVALUATION_*`).
pub fn evaluation_selection(name: &str) -> Selection {
    match std::env::var_os(name) {
        None => Selection::Unset,
        Some(value) if value == "yes" => Selection::Yes,
        Some(_) => Selection::Invalid,
    }
}

/// Is `LELEKA_PUBLIC_EVALUATION` exactly `yes`? Without it no evaluation observer is built.
pub fn public_evaluation_enabled() -> bool {
    std::env::var("LELEKA_PUBLIC_EVALUATION").as_deref() == Ok("yes")
}

/// The file the evaluation writes to (`LELEKA_EVALUATION_OUTPUT`), `None` when unset.
pub fn evaluation_output() -> Option<PathBuf> {
    std::env::var_os("LELEKA_EVALUATION_OUTPUT").map(PathBuf::from)
}

/// The operator's run label of the evaluation (`LELEKA_EVALUATION_NONCE`), `None` when unset or not Unicode.
pub fn evaluation_nonce() -> Option<String> {
    std::env::var("LELEKA_EVALUATION_NONCE").ok()
}

/// The file and the shell script that the `leleka-seal-exec` self-test hands to the child it launches
/// (`LELEKA_SEAL_EXEC_TEST_LAUNCH`, `LELEKA_SEAL_EXEC_TEST_SCRIPT`); `None` outside that test.
pub fn seal_exec_test_hook() -> Option<(String, String)> {
    let file = std::env::var("LELEKA_SEAL_EXEC_TEST_LAUNCH").ok()?;
    let script = std::env::var("LELEKA_SEAL_EXEC_TEST_SCRIPT").ok()?;
    Some((file, script))
}
