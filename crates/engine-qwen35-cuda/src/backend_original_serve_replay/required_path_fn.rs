//! Moved out of the parent module by STRA-338: fn required_path.

#[allow(unused_imports)]
use super::*;

pub(super) fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned input {name}"))
}
