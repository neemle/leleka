//! Implements `Drop for OriginalMmqCopySchedule`.
//! Split out of `copy_ring` to keep its files under the line limit.

use super::OriginalMmqCopySchedule;

impl Drop for OriginalMmqCopySchedule<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
