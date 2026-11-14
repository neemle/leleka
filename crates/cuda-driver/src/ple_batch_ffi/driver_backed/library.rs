//! Owned dlopen handle of the private driver library used by the PLE batch FFI (open, dlclose on drop) and the
//! check helper that turns a nonzero driver return code into Error::Driver.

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
