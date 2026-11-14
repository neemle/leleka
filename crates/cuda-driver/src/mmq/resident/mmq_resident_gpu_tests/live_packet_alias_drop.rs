//! Implements `Drop for LivePacketAlias`.
//! Split out of `mmq_resident_gpu_tests` to keep its files under the line limit.

use super::LivePacketAlias;

impl Drop for LivePacketAlias<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.original;
    }
}
