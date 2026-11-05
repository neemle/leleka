//! Moved out of the parent module by STRA-338: fn check, impl Drop_for_Api.

#[allow(unused_imports)]
use super::*;

pub(super) fn check(name: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Driver {
            operation: name,
            code,
        })
    }
}
impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: `library` is the single dlopen reference taken by `load`; workers hold `Arc<Api>` clones, so this runs after the last user of any function pointer.
        unsafe {
            libc::dlclose(self.library as Handle);
        }
    }
}
