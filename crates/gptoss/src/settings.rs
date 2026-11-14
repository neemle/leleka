//! The only place of this crate that reads the process environment (`env-read` ratchet of `architecture.json`).
//! The reads keep their call sites and their parsing; a later step replaces these functions by a parsed settings value.

use std::env::{self, VarError};
use std::ffi::OsStr;

/// `std::env::var`: the text of an environment variable.
#[inline]
pub(crate) fn var<K: AsRef<OsStr>>(key: K) -> Result<String, VarError> {
    env::var(key)
}
