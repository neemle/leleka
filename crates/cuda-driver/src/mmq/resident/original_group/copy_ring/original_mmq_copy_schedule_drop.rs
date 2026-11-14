//! Drop of OriginalMmqCopySchedule: closes the schedule so its streams, events and host stage are released.

use super::OriginalMmqCopySchedule;

impl Drop for OriginalMmqCopySchedule<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
