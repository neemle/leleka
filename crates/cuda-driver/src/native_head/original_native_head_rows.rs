//! Root of OriginalNativeHeadRows: declares the greedy/submit and sampling submodules and holds their shared imports.

use super::{
    Arg, Cell, Command, Context, DeviceBuffer, Error, HeadOwned, MappedAllocation, NativeHeadFlight,
    NativeHeadSampling, NativeHeadSelection, OriginalCapture, OriginalGpuStream, OriginalNativeHead,
    OriginalNativeHeadRows, Rc, RefCell, Result, SamplerParams, SamplerPath, SamplingScratch, address, admission,
    admit_history_prefix, cmd, combine, disjoint, greedy_entry, projection_commands, transport,
};

mod original_native_head_rows_greedy_submit;
mod original_native_head_rows_sampling;
