//! Parameter block of the Original's gather (copy16) kernel launch: the raw, gate-up and down addresses and
//! 16-byte element counts laid out in the kernel's ABI order.

use super::{BufferHandle, MmqOriginalGatherArguments, Owned, c_void};

impl MmqOriginalGatherArguments {
    pub(crate) fn new(
        raw: [BufferHandle; 3],
        gu: BufferHandle,
        down: BufferHandle,
        gu_bytes: usize,
        down_bytes: usize,
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: literal Original copy16 pointer/i64 ABI. All actual whole
        // inputs and closed destination subspans admitted before construction.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..5].copy_from_slice(&[raw[0].0, raw[1].0, gu.0, raw[2].0, down.0]);
            s.wide[..3].copy_from_slice(&[(gu_bytes / 16) as i64, (gu_bytes / 16) as i64, (down_bytes / 16) as i64]);
            s.parameters[0] = (&raw mut s.addresses[0]).cast();
            s.parameters[1] = (&raw mut s.wide[0]).cast();
            s.parameters[2] = (&raw mut s.addresses[1]).cast();
            s.parameters[3] = (&raw mut s.wide[1]).cast();
            s.parameters[4] = (&raw mut s.addresses[2]).cast();
            s.parameters[5] = (&raw mut s.addresses[3]).cast();
            s.parameters[6] = (&raw mut s.wide[2]).cast();
            s.parameters[7] = (&raw mut s.addresses[4]).cast();
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}
