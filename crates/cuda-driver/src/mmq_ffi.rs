//! Closed ABI storage for immutable upstream MMQ entries; owned through sync.
use super::*;
use crate::mmq::Layout;
use std::ffi::c_void;
#[repr(C)]
struct Storage {
    addresses: [u64; 7],
    wide: [i64; 5],
    integers: [i32; 11],
    divisors: [[u32; 3]; 6],
    parameters: [*mut c_void; 24],
}
struct Owned(std::ptr::NonNull<Storage>);
pub(crate) struct MmqQuantArguments(Owned);
pub(crate) struct MmqArguments(Owned);
pub(crate) struct MmqFixupArguments(Owned);

// Exact integer helper ABI; private owned storage retained through completion.
pub(crate) struct MmqResidentArguments(Owned);

// Exact new IQ3 raw-dot/reducer ABI. No caller-selected kernels or parameter counts.
pub(crate) struct Iq3NativeIntegerArguments(Owned);
pub(crate) struct MmqOriginalSwigluArguments(Owned);

pub(crate) struct MmqOriginalGatherArguments(Owned);

#[path = "mmq_ffi/impl_owned.rs"]
mod impl_owned;
#[allow(unused_imports)]
use impl_owned::fastdiv;
#[path = "mmq_ffi/impl_mmqoriginalgatherarguments.rs"]
mod impl_mmqoriginalgatherarguments;
#[path = "mmq_ffi/impl_mmqresidentarguments.rs"]
mod impl_mmqresidentarguments;
