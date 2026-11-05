//! Moved out of the parent module by STRA-338: impl MappedExpertBank (3).

#[allow(unused_imports)]
use super::*;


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
