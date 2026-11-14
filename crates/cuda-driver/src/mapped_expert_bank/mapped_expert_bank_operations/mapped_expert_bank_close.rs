//! Closing a MappedExpertBank: close() and retain_uncertain(), which poisons the context and leaks the bank's
//! ABI and registrations when completion is uncertain, since the device may still read them.

use super::{MappedExpertBank, Result};

impl<'ctx> MappedExpertBank<'ctx> {
    pub(in super::super) fn retain_uncertain(&mut self) {
        self.context.poisoned.set(true);
        if let Some(api) = self.api.take() {
            std::mem::forget(api);
        }
        std::mem::forget(std::mem::take(&mut self.banks));
        // Banks retain the identical original Rc<Box> catalog bytes.
        self.closed = true;
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
