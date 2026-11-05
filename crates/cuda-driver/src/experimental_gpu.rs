//! Closed CUDA programs for the EXPERIMENTAL Strata modes (Q4_0 / hybrid K8V4 / rotated KV, keyless V-only KV,
//! KV streaming, control vectors). Linux 64-bit + `cuda-driver` only.
//!
//! Contract, in the style of the neighbouring closed programs:
//! - a program only opens when an enabled [`OptIn`] mode needs it AND its PTX matches a Root-frozen pin; with the
//!   shipped zero pins the first use fails closed before any driver call;
//! - the module is loaded once per context and cached (`Context::close` unloads it);
//! - callers pass only admitted buffers (same context, whole-allocation extents of at least the size the
//!   geometry implies, 16-byte aligned, no overlap with anything a launch writes) and validated shapes; entry
//!   names, block sizes and argument layouts are the fixed tables of `experimental.rs`, cross-checked there
//!   against the `.cu` text;
//! - every attempted launch sequence is drained with exactly ONE `cuCtxSynchronize`; an uncertain completion
//!   poisons the context and leaks the raw-owned argument tables.
//!
//! The device index buffers (page tables, id lists, step records) are data the kernels trust exactly as the
//! Original's do; the facade bounds the pool/scratch arithmetic, not the contents of those index buffers.
//!
//! STATUS: compiled only by `cargo check --target x86_64-unknown-linux-gnu`. No PTX exists yet and no GPU run
//! has happened; the `#[ignore]`d smoke is `experimental_gpu_smoke.rs`.

use crate::{
    Context, DeviceBuffer, Error, combine,
    experimental::{
        self, ATTN_CHUNK_M2, ATTN_CHUNK_M3, ATTN_CHUNK_M4, ATTN_MERGE, Arg, COPY_U4, CVEC_APPLY,
        Entry, ExperimentalError, FWHT256, KEYLESS_ROUTE, KvShape, LoadedProgram, OptIn, Program,
        Q4_APPEND_BATCH, Q4_APPEND_STEP, Q4_GATHER_STEP, Q8_APPEND_STEP, Q8_GATHER_STEP,
        RING_TABLE, Result, STEP_BYTES, STREAM_COPY, STREAM_RESET, STREAM_RESOLVE, admit, invalid,
    },
    ffi,
};
use leleka_experimental_ref::{
    attn,
    kv_stream::CTL_INTS,
    layout::{StreamFormat, stream_runs},
};
use std::rc::Rc;

type DriverResult<T> = std::result::Result<T, Error>;

/// A handle to one cached experimental program of a context.
pub struct Experimental<'c> {
    context: &'c Context<'c>,
    program: Program,
    loaded: LoadedProgram,
}

#[derive(Clone, Copy)]
struct Admitted {
    handle: ffi::BufferHandle,
    bytes: usize,
    writes: bool,
}

struct Launch {
    function: ffi::FunctionHandle,
    grid: [u32; 3],
    block: [u32; 3],
    args: ffi::KarLevelsArgs,
}

/// A paged KV pool's shape plus how many pages / page-table entries its buffers hold.
#[derive(Clone, Copy, Debug)]
pub struct Paged {
    pub shape: KvShape,
    /// Pages in the pool arrays (slots of a streamed cache).
    pub pages: u64,
    /// Entries (ints) in the page table.
    pub table_entries: u64,
}

/// The residency-map buffers of one streamed layer (`KvStreamMap`): all device ints.
pub struct StreamMap<'b, 'c> {
    pub page_table: &'b mut DeviceBuffer<'c>,
    pub slot_block: &'b mut DeviceBuffer<'c>,
    pub slot_stamp: &'b mut DeviceBuffer<'c>,
    pub slot_ref: &'b mut DeviceBuffer<'c>,
    pub ctl: &'b mut DeviceBuffer<'c>,
    pub miss_block: &'b mut DeviceBuffer<'c>,
    pub miss_slot: &'b mut DeviceBuffer<'c>,
}

/// The pool arrays an experimental attention mode reads.
pub enum AttnPools<'b, 'c> {
    /// Mode 2: Q4_0 keys and values.
    Q4 {
        k_q4: &'b DeviceBuffer<'c>,
        v_q4: &'b DeviceBuffer<'c>,
    },
    /// Mode 3: INT8 keys, Q4_0 values.
    K8V4 {
        k_q: &'b DeviceBuffer<'c>,
        k_scale: &'b DeviceBuffer<'c>,
        v_q4: &'b DeviceBuffer<'c>,
    },
    /// Mode 4: V-only INT8; keys rebuilt by RoPE from the value rows (cos/sin `[cell][32]`, optional M-RoPE
    /// positions `[cell][3]`).
    Keyless {
        v_q: &'b DeviceBuffer<'c>,
        v_scale: &'b DeviceBuffer<'c>,
        cos: &'b DeviceBuffer<'c>,
        sin: &'b DeviceBuffer<'c>,
        mrope: Option<&'b DeviceBuffer<'c>>,
    },
}

// ------------------------------------------------------------------------------------- launch builder

/// Builds one launch: every pointer is admitted as it is added, scalars are typed, and `finish` checks the
/// recorded kinds against the entry's fixed signature before anything can reach the driver.
struct Call<'g, 'c> {
    gpu: &'g Experimental<'c>,
    entry: usize,
    args: Vec<ffi::KarArgument>,
    kinds: Vec<Arg>,
    admitted: Vec<Admitted>,
}

mod impl_context;
#[allow(unused_imports)]
use impl_context::i32_of;
#[allow(unused_imports)]
use impl_context::i64_of;
mod impl_experimental;
mod impl_streammap;
#[allow(unused_imports)]
use impl_streammap::failure;
