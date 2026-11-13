//! Functions: `required_path`.
//! Split out of `original_serve_replay` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

pub(super) fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned input {name}"))
}
