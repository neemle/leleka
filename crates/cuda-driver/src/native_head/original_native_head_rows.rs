//! Groups the submodules `original_native_head_rows_greedy_submit`, `original_native_head_rows_sampling`.
//! Split out of `native_head` to keep its files under the line limit.

use super::{
    Arg, Cell, Command, Context, DeviceBuffer, Error, HeadOwned, MappedAllocation, NativeHeadFlight,
    NativeHeadSampling, NativeHeadSelection, OriginalCapture, OriginalGpuStream, OriginalNativeHead,
    OriginalNativeHeadRows, Rc, RefCell, Result, SamplerParams, SamplerPath, SamplingScratch, address, admission,
    admit_history_prefix, cmd, combine, disjoint, greedy_entry, projection_commands, transport,
};

mod original_native_head_rows_greedy_submit;
mod original_native_head_rows_sampling;
