//! Moved out of the parent module by STRA-338: impl Drop_for_LivePacketAlias.

#[allow(unused_imports)]
use super::*;

impl Drop for LivePacketAlias<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.original;
    }
}
