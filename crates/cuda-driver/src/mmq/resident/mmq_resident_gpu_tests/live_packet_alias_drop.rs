//! Drop of LivePacketAlias: puts back the original buffer handle that the alias test view had swapped out.

use super::LivePacketAlias;

impl Drop for LivePacketAlias<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.original;
    }
}
