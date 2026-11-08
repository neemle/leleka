//! Genuine Original INT8 KV: page4, two heads, 256 dimensions, four F16 scales.
//! Immutable snapshots are completed byte ownership, never a runtime causal certificate.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, LaunchGeometry, Module};
use crate::qsa_prompt_host_ffi::MappedAllocation;
use crate::qsa_prompt_resolver::{PoolAddresses, Resolver, SelectedRows};
use crate::serving_context::geometry;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
use std::rc::Rc;
// The `pub const` sizes below are the frozen TRAINED-context (262144 cells) values and are kept for the
// public API; every internal use derives the size of the configured serving context from
// `serving_context::geometry()`, which equals these at the default (asserted in `leleka-context`).
pub const QSA_PROMPT_MAX_CELLS: usize = 262144;
/// Device bytes of one layer at the DEFAULT resident window (32768 cells); a configured `--kv-resident`
/// window changes it (`QsaPromptKv::allocated_bytes` reports the actual owner).
pub const QSA_PROMPT_RESIDENT_BYTES: usize = 34_865_152 + 163_904;
pub const QSA_PROMPT_STAGE_BYTES: usize = 277_086_212; // four pools, identity table,4B status
pub const QSA_PROMPT_HOST_PAGE_BYTES: usize = 4224;
pub const QSA_PROMPT_MAX_SNAPSHOT_PAYLOAD_BYTES: usize = 276_824_064;
/// Rust-owned table/page/control storage bound, excluding allocator-private overhead.
pub const QSA_PROMPT_MAX_SNAPSHOT_METADATA_BYTES: usize = std::mem::size_of::<Snapshot>()
    + 2 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Origin>()
    + 2 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Box<[Rc<Page>]>>()
    + 2 * std::mem::size_of::<usize>()
    + 65536 * (std::mem::size_of::<Rc<Page>>() + std::mem::size_of::<Page>() + 2 * std::mem::size_of::<usize>());
pub const QSA_PROMPT_MAPPED_HOST_BYTES: usize = 276_825_088;
const RESERVE: usize = 128 * 1024 * 1024;
const PAGE: [usize; 4] = [2048, 2048, 64, 64];
/// A real borrowed normalized/RoPE K and raw V pair. Shape is not readiness.
pub struct QsaKvInputs<'loan, 'buffers> {
    keys: &'loan DeviceBuffer<'buffers>,
    values: &'loan DeviceBuffer<'buffers>,
    t: usize,
}
struct Origin;
#[derive(Clone)]
pub struct QsaKvOwnerId(Rc<Origin>);
struct Page {
    bytes: [Box<[u8]>; 4],
}
struct Snapshot {
    origin: Rc<Origin>,
    pages: Rc<Box<[Rc<Page>]>>,
    end: usize,
}
#[derive(Clone)]
pub struct QsaKvSnapshot(Rc<Snapshot>);
/// Actual completed append, retaining the original p0 and real row count.
pub struct CompletedQsaKvAppend {
    final_snapshot: QsaKvSnapshot,
    first: usize,
    rows: usize,
}
struct Pools<'ctx> {
    buffers: [Option<DeviceBuffer<'ctx>>; 4],
    table: Option<DeviceBuffer<'ctx>>,
}
/// Per-layer actual32K resident pool. The host snapshot remains authoritative on rollback.
pub struct QsaPromptKv<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    pools: Pools<'ctx>,
    current: Option<Rc<Snapshot>>,
    mapped_current: Option<Rc<Snapshot>>,
    mapped: Option<MappedAllocation>,
    resolver: Option<Resolver<'ctx>>,
    /// Resident pages (VRAM slots) of this owner, fixed at construction (`--kv-resident` / 4).
    slots: usize,
    failed: bool,
}
/// ONE model-owned full-context staging pool; shared serially among QSA layers.
pub struct QsaPromptStage<'ctx> {
    context: &'ctx Context<'ctx>,
    pools: Pools<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    current: Option<Rc<Snapshot>>,
    failed: bool,
}

#[path = "qsa_prompt_device_kv.rs"]
mod device_kv;

#[path = "qsa_mapped_journal.rs"]
mod mapped_journal;
pub use mapped_journal::{OriginalQsaMappedAppend, OriginalQsaMappedJournal, OriginalQsaMappedPrefix};

#[path = "qsa_resident_transport.rs"]
mod resident_transport;
pub use resident_transport::{OriginalQsaResidentTransport, set_qsa_prefetch_override};

mod offsets_fn;
#[allow(unused_imports)]
use offsets_fn::admit;
#[allow(unused_imports)]
use offsets_fn::bytes_i32;
#[allow(unused_imports)]
pub(crate) use offsets_fn::checked;
#[allow(unused_imports)]
use offsets_fn::offsets;
#[allow(unused_imports)]
use offsets_fn::resident_runs;
#[allow(unused_imports)]
use offsets_fn::stage_runs;
mod impl_drop_for_qsapromptkv;
mod impl_qsapromptkv;
#[allow(unused_imports)]
pub(crate) use impl_drop_for_qsapromptkv::read_range;
