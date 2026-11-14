//! Fixed lossless byte transport. Runtime, not this driver, authenticates page provenance.
use super::{Cell, Context, DeviceBuffer, Error, Rc, Result, combine, ffi};
#[cfg(test)]
use super::{Device, Driver};
use crate::qwen_ffi::{self, Operation};

const CELLS: usize = 2051;
const LAYERS: usize = 12;
const CELL: usize = 1024;
const PACKED: usize = CELLS * CELL;
const CACHE: usize = LAYERS * PACKED;
const MAP: usize = CELLS * 4;
const SIZES: [usize; 8] = [CACHE, CACHE, PACKED, PACKED, PACKED, PACKED, MAP, MAP];
const TOTAL: usize = 58_822_680;
const RESERVE: usize = 128 * 1024 * 1024;
const PTX: &[u8] = concat!(include_str!("qsa_selected_kv.ptx"), "\0").as_bytes();
// Root replaces these ONLY after real offline NVCC output is pinned in a new derivative.
const PTX_SHA: Option<[u8; 32]> = Some([
    79, 42, 210, 4, 16, 155, 221, 151, 74, 124, 150, 93, 8, 217, 6, 74, 245, 39, 86, 177, 246, 252, 21, 2, 127, 71,
    125, 226, 253, 136, 63, 146,
]);
const PTX_BYTES: Option<usize> = Some(3842);

/// Eight fixed allocations, exclusive current-generation products, no public raw carrier.
pub struct QsaSelectedKvWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 8],
    modules: [Option<ffi::ModuleHandle>; 2],
    functions: Option<[ffi::FunctionHandle; 3]>,
    initialized: Vec<bool>,
    generation: u64,
    failed: Cell<bool>,
}

/// The KV cells a selected-KV request fills: their slots and the packed K and V rows to scatter into them.
#[derive(Clone, Copy, Default)]
pub struct QsaKvMisses<'a> {
    pub slots: &'a [u32],
    pub keys: &'a [u8],
    pub values: &'a [u8],
}
pub struct QsaSelectedKvProducts<'lease, 'ctx> {
    workspace: &'lease mut QsaSelectedKvWorkspace<'ctx>,
    width: u32,
    generation: u64,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod selected_kv_installed;

mod asset;
#[allow(unused_imports)]
pub(crate) use asset::asset;
mod qsa_selected_kv_attend_io;
mod qsa_selected_kv_workspace;
#[allow(unused_imports)]
use qsa_selected_kv_attend_io::owned_bytes;
#[allow(unused_imports)]
use qsa_selected_kv_attend_io::slot_bytes;
