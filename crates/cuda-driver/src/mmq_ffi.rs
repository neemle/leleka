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

/// The buffers of one grouped Original projection: weights, packed activation, output and the optional fixup scratch.
#[derive(Clone, Copy)]
pub(crate) struct MmqGroupBuffers {
    pub(crate) weights: BufferHandle,
    pub(crate) packed: BufferHandle,
    pub(crate) output: BufferHandle,
    pub(crate) tmp: Option<BufferHandle>,
}
/// The row ids and the per-expert bounds that route rows to experts.
#[derive(Clone, Copy)]
pub(crate) struct MmqGroupRouting {
    pub(crate) ids: BufferHandle,
    pub(crate) bounds: BufferHandle,
}
/// The grouped geometry shared by the producer and the fixup: experts, the largest per-expert row count and the tile
/// width.
#[derive(Clone, Copy)]
pub(crate) struct MmqGroupShape {
    pub(crate) experts: u32,
    pub(crate) max_rows: u32,
    pub(crate) width: u32,
}
/// The element counts of one gather: the total rows, the group size and the block count.
#[derive(Clone, Copy)]
pub(crate) struct MmqGatherShape {
    pub(crate) total: u32,
    pub(crate) group: u32,
    pub(crate) blocks: u32,
}

#[path = "mmq_ffi/impl_owned.rs"]
mod impl_owned;
#[allow(unused_imports)]
use impl_owned::fastdiv;
#[path = "mmq_ffi/impl_mmqoriginalgatherarguments.rs"]
mod impl_mmqoriginalgatherarguments;
#[path = "mmq_ffi/impl_mmqresidentarguments.rs"]
mod impl_mmqresidentarguments;
