//! Drop of the copy Ring: runs the ordered close so the ring slots, events and host stage are released.

use super::Ring;

impl Drop for Ring<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
