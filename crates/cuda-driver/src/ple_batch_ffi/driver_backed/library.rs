//! Methods of `Library`: `open`. Implements `Drop for Library`. Functions: `check`.
//! Split out of `enabled` to keep its files under the line limit.

use super::{CStr, Error, Library, Result, c_int};

impl Library {
    pub(super) fn open(name: &'static CStr) -> Result<Self> {
        // SAFETY: fixed private library name, owned dlopen reference.
        let ptr = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if ptr.is_null() { Err(Error::LibraryUnavailable) } else { Ok(Self(ptr)) }
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: actual owned dlopen handle.
        unsafe {
            libc::dlclose(self.0);
        }
    }
}
pub(super) fn check(op: &'static str, code: c_int) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(Error::Driver { operation: op, code }) }
}
