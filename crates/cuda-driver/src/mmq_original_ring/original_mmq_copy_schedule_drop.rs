//! Moved out of the parent module by STRA-338: impl Drop_for_OriginalMmqCopySchedule.

#[allow(unused_imports)]
use super::*;

impl Drop for OriginalMmqCopySchedule<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
