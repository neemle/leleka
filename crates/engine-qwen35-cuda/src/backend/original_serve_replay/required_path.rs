//! Reads an operator-owned input path from an environment variable for the replay and the GPU proofs; a missing
//! variable panics with its name, so a proof never runs against a guessed file.

use super::{PathBuf, env};

pub(super) fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned input {name}"))
}
