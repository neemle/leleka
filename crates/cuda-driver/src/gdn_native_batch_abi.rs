//! Closed kernel-parameter storage for the Strata-prefill GDN module and the
//! native FP16 dequantization module. Every launch owns its own stable Box so
//! the pointees never move between enqueue and the single final synchronize.
//! Declared as a child of `ffi` (like `mmq_ffi.rs`) for access to `BufferHandle`.
use super::{BufferHandle, Error, Result};
use std::ffi::c_void;

/// Most parameters any kernel of the two modules takes.
pub(crate) const MAX_ARGS: usize = 8;

/// One kernel parameter, in declaration order. Pointers are device addresses of
/// admitted allocations; `NullPointer` is the original's optional output.
#[derive(Clone, Copy)]
pub(crate) enum KernelArg {
    Pointer(BufferHandle),
    NullPointer,
    I64(i64),
    U32(u32),
    F32(f32),
}

#[repr(C)]
struct Storage {
    // Each argument occupies its own 8-byte little-endian slot; the 4-byte
    // scalars live in the low half, which is where the kernel reads them.
    slots: [u64; MAX_ARGS],
    parameters: [*mut c_void; MAX_ARGS],
}

pub(crate) struct GdnPrefillArguments(std::ptr::NonNull<Storage>);

impl GdnPrefillArguments {
    pub(crate) fn new(args: &[KernelArg]) -> Result<Self> {
        if args.is_empty() || args.len() > MAX_ARGS {
            return Err(Error::InvalidQwenShape);
        }
        let owner =
            Box::into_raw(Box::new(Storage { slots: [0; MAX_ARGS], parameters: [std::ptr::null_mut(); MAX_ARGS] }));
        let owner = std::ptr::NonNull::new(owner).expect("Box is non-null");
        // SAFETY: freshly allocated, uniquely owned, stable storage; the
        // parameter pointers target this same Box and live until `Drop`.
        unsafe {
            let s = &mut *owner.as_ptr();
            for (i, arg) in args.iter().enumerate() {
                s.slots[i] = match *arg {
                    KernelArg::Pointer(handle) => handle.0,
                    KernelArg::NullPointer => 0,
                    KernelArg::I64(v) => v as u64,
                    KernelArg::U32(v) => u64::from(v),
                    KernelArg::F32(v) => u64::from(v.to_bits()),
                };
                s.parameters[i] = (&raw mut s.slots[i]).cast();
            }
        }
        Ok(Self(owner))
    }
    pub(crate) fn parameters(&mut self) -> *mut *mut c_void {
        // SAFETY: stable uniquely owned storage retained by the caller through
        // completion of the launch (final synchronize and context pop).
        unsafe { (&raw mut (*self.0.as_ptr()).parameters).cast() }
    }
}

impl Drop for GdnPrefillArguments {
    fn drop(&mut self) {
        // SAFETY: reconstructed exactly once after completion; on completion
        // uncertainty the owner is `mem::forget`-ed by the drain instead.
        unsafe { drop(Box::from_raw(self.0.as_ptr())) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_slots_hold_little_endian_low_halves_and_parameters_point_at_slots() {
        let mut a = GdnPrefillArguments::new(&[
            KernelArg::Pointer(BufferHandle(0x10_0000)),
            KernelArg::NullPointer,
            KernelArg::I64(-3),
            KernelArg::U32(7),
            KernelArg::F32(1.5),
        ])
        .unwrap();
        let p = a.parameters();
        // SAFETY: five initialised parameters in the owned Box.
        unsafe {
            assert_eq!(*(*p.add(0)).cast::<u64>(), 0x10_0000);
            assert_eq!(*(*p.add(1)).cast::<u64>(), 0);
            assert_eq!(*(*p.add(2)).cast::<i64>(), -3);
            assert_eq!(*(*p.add(3)).cast::<u32>(), 7);
            assert_eq!(*(*p.add(4)).cast::<f32>(), 1.5);
        }
    }

    #[test]
    fn empty_and_oversized_argument_lists_are_refused() {
        assert!(GdnPrefillArguments::new(&[]).is_err());
        assert!(GdnPrefillArguments::new(&[KernelArg::U32(0); MAX_ARGS + 1]).is_err());
    }
}
