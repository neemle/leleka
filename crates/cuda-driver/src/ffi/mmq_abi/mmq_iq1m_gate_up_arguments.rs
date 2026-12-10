//! Parameter block of the IQ1_M Gate/Up launch of the Qwen4-35B files: the staged experts, the activations, the
//! routing and the output, laid out in the ABI order of `leleka_iq1m_group_gate_up`.

use super::{BufferHandle, MmqGroupRouting, MmqIq1MGateUpArguments, Owned, c_void};

impl MmqIq1MGateUpArguments {
    /// `rows` and `columns` are those of the whole Gate+Up matrix of one expert; `ids` map the sorted pairs to rows
    /// of `x`.
    pub(crate) fn new(
        (weights, x, out): (BufferHandle, BufferHandle, BufferHandle),
        routing: MmqGroupRouting,
        (rows, columns, experts): (u32, u32, u32),
    ) -> Self {
        let owner = Owned::new();
        // SAFETY: literal pointer x5 / int x3 ABI of the kernel; every buffer was admitted by the caller and the
        // storage is the stable owned Box kept until the stream drains.
        unsafe {
            let s = &mut *owner.0.as_ptr();
            s.addresses[..5].copy_from_slice(&[weights.0, x.0, routing.ids.0, routing.bounds.0, out.0]);
            s.integers[..3].copy_from_slice(&[rows as i32, columns as i32, experts as i32]);
            for i in 0..5 {
                s.parameters[i] = (&raw mut s.addresses[i]).cast();
            }
            for i in 0..3 {
                s.parameters[i + 5] = (&raw mut s.integers[i]).cast();
            }
        }
        Self(owner)
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        self.0.parameters()
    }
}
