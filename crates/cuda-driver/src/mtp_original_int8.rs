//! Literal Original MTP INT8 ring and record_forward(full=false) attention tail.
//! Input/GR and runtime causal authority are separate genuine producer obligations.
//! No F16 ring, whole warm_step, prompt-attention, or host-float readiness substitute.
#[path = "mtp_original_int8_ffi.rs"]
#[allow(unsafe_code)]
mod abi;
#[path = "mtp_original_ring_state.rs"]
mod ring_state;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
use abi::{Arg, Arguments, MappedOwner, Module};
use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    rc::Rc,
};

pub const MTP_ORIGINAL_WINDOW: usize = 32768;
/// The MTP drafter bank is FROZEN at the trained 262144-cell geometry (its mapped host image, page table and
/// ring layouts are literal). It is deliberately NOT derived from the serving context:
/// `validate_existing_int8_bank` refuses any other session geometry, and the runtime refuses the MTP modes for a
/// context past the trained one. Re-deriving and qualifying it is a separate piece of work.
pub const MTP_ORIGINAL_MAX_CELLS: usize = 262144;
pub const MTP_ORIGINAL_PINNED_HOST_BYTES: usize = 276825088;
pub const MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES: usize = 276824064;
const RESERVE: usize = 128 * 1024 * 1024;
const PAGE_BYTES: [usize; 4] = [2048, 2048, 64, 64];
const HOST_RUNS: [usize; 4] = [134217728, 134217728, 4194304, 4194304];
const HOST_OFFSETS: [usize; 4] = [0, 134217728, 268435456, 272629760];
const CHUNKS: usize = 512;
const SCRATCH_FLOATS: usize = CHUNKS * 24 * (256 + 2);
const STATUS_WORDS: usize = 21; // four leading stages, two per real row, final scale scan
const TAIL_ENTRIES: &[&std::ffi::CStr] = &[
    c"mtp_original_quantize",
    c"mtp_original_q80_1",
    c"mtp_original_q80_2",
    c"mtp_original_q80_3",
    c"mtp_original_q80_4",
    c"mtp_original_q80_5",
    c"mtp_original_q80_6",
    c"mtp_original_q80_7",
    c"mtp_original_q80_8",
    c"mtp_original_knorm",
    c"mtp_original_krope",
    c"mtp_original_finite",
    c"mtp_original_q8_guard",
];
const KV_ENTRIES: &[&std::ffi::CStr] = &[
    c"mtp_original_append",
    c"mtp_original_ring_table",
    c"mtp_original_window_ids",
    c"mtp_original_encoded_guard",
];
const ATTN_ENTRIES: &[&std::ffi::CStr] = &[
    c"leleka_qsa_prompt_guard",
    c"leleka_qsa_decode_chunk",
    c"leleka_qsa_decode_merge",
    c"leleka_qsa_prompt_output_guard",
];
struct Origin;
#[derive(Clone)]
pub struct MtpInt8OwnerId(Rc<Origin>);
impl MtpInt8OwnerId {
    pub fn same_owner(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[path = "mtp_original_logical_prefix.rs"]
mod logical_prefix;
pub use logical_prefix::OriginalMtpSkippedPrefix;
// The literal prefill producer is an MTP child because it borrows this
// owner's private ring/state types.  Its public contracts are re-exported by
// the crate integration point below.
#[path = "mtp_original_prefill.rs"]
mod prefill;
pub(crate) use prefill::session_assets_sealed;
pub use prefill::{
    CompletedDraftKv, CompletedOriginalMtpDraft, DraftKvFallback, DraftKvOutcome, DraftKvPolicy,
    OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpEmbedding, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpPrefill,
    OriginalMtpPrefillWeights, OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    OriginalMtpStepOutput,
};
/// `LELEKA_MTP_SNAPSHOT_MEMO=off`: scan every page of a snapshot on each `validate_snapshot` (the earlier behaviour; the A/B control).
fn snapshot_memo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LELEKA_MTP_SNAPSHOT_MEMO").is_ok_and(|v| v == "off" || v == "0"))
}
struct Page {
    runs: [Box<[u8]>; 4],
}
/// The immutable page list of a snapshot, in chunks of `PAGES_PER_CHUNK` so that the next snapshot of a speculation round shares every
/// chunk the round did not touch: the page list is O(context / 4) long (65,536 pages at 256k) and the round changes its last few entries only.
#[derive(Clone)]
struct Pages {
    chunks: Rc<Vec<Rc<Vec<Rc<Page>>>>>,
    len: usize,
}
const PAGES_PER_CHUNK: usize = 256;
impl Pages {
    fn empty() -> Self {
        Self { chunks: Rc::new(Vec::new()), len: 0 }
    }
    fn from_vec(pages: Vec<Rc<Page>>) -> Self {
        let len = pages.len();
        let chunks = pages.chunks(PAGES_PER_CHUNK).map(|c| Rc::new(c.to_vec())).collect();
        Self { chunks: Rc::new(chunks), len }
    }
    /// The first `keep` pages of `self` (`keep <= len`), then `tail`. Whole chunks inside `keep` are shared, not copied.
    fn with_tail(&self, keep: usize, tail: Vec<Rc<Page>>) -> Self {
        let keep = keep.min(self.len);
        let whole = keep / PAGES_PER_CHUNK;
        let mut chunks: Vec<Rc<Vec<Rc<Page>>>> = Vec::with_capacity(whole + 1 + tail.len() / PAGES_PER_CHUNK);
        chunks.extend(self.chunks[..whole].iter().cloned());
        let mut open: Vec<Rc<Page>> = Vec::with_capacity(PAGES_PER_CHUNK);
        if keep % PAGES_PER_CHUNK != 0 {
            open.extend(self.chunks[whole][..keep % PAGES_PER_CHUNK].iter().cloned());
        }
        let len = keep + tail.len();
        for page in tail {
            open.push(page);
            if open.len() == PAGES_PER_CHUNK {
                chunks.push(Rc::new(std::mem::replace(&mut open, Vec::with_capacity(PAGES_PER_CHUNK))));
            }
        }
        if !open.is_empty() {
            chunks.push(Rc::new(open));
        }
        Self { chunks: Rc::new(chunks), len }
    }
    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, p: usize) -> Option<&Rc<Page>> {
        if p >= self.len {
            return None;
        }
        self.chunks.get(p / PAGES_PER_CHUNK)?.get(p % PAGES_PER_CHUNK)
    }
    fn iter(&self) -> impl Iterator<Item = &Rc<Page>> {
        self.chunks.iter().flat_map(|c| c.iter())
    }
}
struct Snapshot {
    origin: Rc<Origin>,
    pages: Pages,
    end: usize,
    /// The pages up to `end` were checked to have the exact run sizes (`validate_snapshot`). The snapshot is immutable, so the
    /// answer cannot change; the scan is O(context / 4) and ran several times per speculation round.
    checked: Cell<bool>,
}
/// Immutable actual encoded bytes; runtime binds these to its genuine MTP epoch.
#[derive(Clone)]
pub struct MtpInt8Snapshot(Rc<Snapshot>);
impl MtpInt8Snapshot {
    pub fn owner_id(&self) -> MtpInt8OwnerId {
        MtpInt8OwnerId(self.0.origin.clone())
    }
    pub fn next_position(&self) -> usize {
        self.0.end
    }
    pub fn encoded_bytes(&self) -> usize {
        self.0.pages.len() * 4224
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 8 * std::mem::size_of::<usize>()
            + self.0.pages.len()
                * (std::mem::size_of::<Rc<Page>>()
                    + std::mem::size_of::<Page>()
                    + 2 * std::mem::size_of::<usize>())
    }
}
/// Created only inside the actual driver input+fused-GR producer integration.
/// Public constructors accepting arbitrary floats or a caller readiness bit do not exist.
pub struct MtpOriginalMixed<'loan, 'buffers> {
    mixed: &'loan DeviceBuffer<'buffers>,
    first: usize,
    rows: usize,
}
impl<'loan, 'buffers> MtpOriginalMixed<'loan, 'buffers> {
    pub(crate) fn from_completed_gr(
        c: &Context<'_>,
        mixed: &'loan DeviceBuffer<'buffers>,
        first: usize,
        rows: usize,
    ) -> Result<Self> {
        rows_range(first, rows, 8)?;
        checked(c, mixed, rows * 2560 * 4)?;
        Ok(Self { mixed, first, rows })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn first_position(&self) -> usize {
        self.first
    }
}
/// Real native normalized/RoPE query, minted by the actual scalar full-draft producer.
pub struct MtpOriginalQuery<'loan, 'buffers> {
    query: &'loan DeviceBuffer<'buffers>,
}
impl<'loan, 'buffers> MtpOriginalQuery<'loan, 'buffers> {
    pub(crate) fn from_completed_native(
        c: &Context<'_>,
        query: &'loan DeviceBuffer<'buffers>,
    ) -> Result<Self> {
        checked(c, query, 6144 * 4)?;
        Ok(Self { query })
    }
}
/// Replay completion retains actual ring and immutable whole-weight/input loans.
pub struct CompletedMtpKvReplay<'loan, 'ctx, 'buffers, 'weights> {
    owner: &'loan mut MtpOriginalInt8<'ctx>,
    snapshot: MtpInt8Snapshot,
    _mixed: &'loan MtpOriginalMixed<'loan, 'buffers>,
    _weights: [&'loan DeviceBuffer<'weights>; 3],
    first: usize,
    rows: usize,
}
impl CompletedMtpKvReplay<'_, '_, '_, '_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn final_snapshot(&self) -> &MtpInt8Snapshot {
        &self.snapshot
    }
    /// End can only be derived from a real row of this completed append.
    pub fn snapshot_after(&self, row: usize) -> Result<MtpInt8Snapshot> {
        self.owner.validate()?;
        if row >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        Ok(MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.snapshot.0.origin.clone(),
            pages: self.snapshot.0.pages.clone(),
            end: self.first + row + 1,
            checked: std::cell::Cell::new(self.snapshot.0.checked.get()),
        })))
    }
    pub fn into_final_snapshot(self) -> MtpInt8Snapshot {
        self.snapshot
    }
}
pub struct CompletedMtpAttention<'loan, 'ctx, 'buffers> {
    owner: &'loan mut MtpOriginalInt8<'ctx>,
    _snapshot: &'loan MtpInt8Snapshot,
    _query: &'loan MtpOriginalQuery<'loan, 'buffers>,
}
impl CompletedMtpAttention<'_, '_, '_> {
    pub fn with_output<R>(&self, f: impl FnOnce(&DeviceBuffer<'_>) -> Result<R>) -> Result<R> {
        self.owner.validate()?;
        f(self.owner.buffer(11)?)
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let bytes = self.owner.buffer(11)?.copy_to_owned(6144 * 4)?;
        let mut out = Vec::new();
        out.try_reserve_exact(6144)
            .map_err(|_| Error::HostAllocation)?;
        for x in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(
                x.try_into().map_err(|_| Error::InvalidSize)?,
            ));
        }
        Ok(out.into_boxed_slice())
    }
}
enum Command {
    Kernel {
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        args: Arguments,
    },
    Copy {
        dst: u64,
        src: u64,
        bytes: usize,
    },
}
/// Actual model-lifetime physical allocations. Causal current/generation lives
/// only on MtpOriginalInt8. Graph resources retain this Rc without a RefCell loan.
/// Only bounded CPU mapped-page accesses take short exclusive mapped borrows.
struct PhysicalRing<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    sizes: [usize; 15],
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    modules: [Option<Module>; 3],
    mapped: RefCell<Option<MappedOwner>>,
    selected: Option<ring_state::Selected<'ctx>>,
    failed: Cell<bool>,
    active: Cell<bool>,
}
/// Opaque genuine physical retention minted only by this ring. No caller pointer,
/// bytes or ready marker can construct a token. It is not a causal state proof.
pub struct MtpOriginalRingResources<'ctx> {
    physical: Rc<PhysicalRing<'ctx>>,
}
impl Clone for MtpOriginalRingResources<'_> {
    fn clone(&self) -> Self {
        Self {
            physical: Rc::clone(&self.physical),
        }
    }
}
impl MtpOriginalRingResources<'_> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate_context(c)
    }
    pub fn owner_id(&self) -> MtpInt8OwnerId {
        MtpInt8OwnerId(self.physical.origin.clone())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.physical
            .buffers
            .iter()
            .flatten()
            .map(|b| b.bytes)
            .sum::<usize>()
            + self
                .physical
                .selected
                .as_ref()
                .map_or(0, |s| s.unique_bytes())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<PhysicalRing<'_>>()
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of::<Self>()
    }
}
impl PhysicalRing<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if !self.active.get()
            || self.failed.get()
            || c.is_poisoned()
            || c.handle.is_none()
            || self.modules.iter().any(Option::is_none)
            || (self.selected.is_none()
                && self
                    .mapped
                    .try_borrow()
                    .map_err(|_| Error::InvalidQwenShape)?
                    .is_none())
        {
            return Err(Error::ContextPoisoned);
        }
        for (i, b) in self.buffers.iter().enumerate() {
            if let Some(b) = b {
                checked(c, b, self.sizes[i])?;
            } else if !self.selected.as_ref().is_some_and(|s| s.provides(i)) {
                return Err(Error::ContextPoisoned);
            }
        }
        if let Some(s) = &self.selected {
            s.validate(c)?;
        }
        Ok(())
    }
    fn close_inner(&mut self) -> Result<()> {
        self.active.set(false);
        self.failed.set(true);
        let mut result = Ok(());
        // Same original module -> mapped -> device order and primary arbitration.
        // A poisoned Context retains every actual physical owner and its charge.
        for m in &mut self.modules {
            if let Some(module) = m.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(module);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(module.close(), g.finish()),
                        Err(e) => {
                            self.context.poison();
                            std::mem::forget(module);
                            Err(e)
                        }
                    }
                };
                if close.is_err() {
                    self.context.poison();
                }
                result = combine(result, close);
            }
        }
        if let Some(mut mapped) = self.mapped.get_mut().take() {
            let close = if self.context.is_poisoned() {
                std::mem::forget(mapped);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        let op = mapped.close();
                        let pop = g.finish();
                        combine(op, pop)
                    }
                    Err(e) => {
                        self.context.poison();
                        std::mem::forget(mapped);
                        Err(e)
                    }
                }
            };
            if close.is_err() {
                self.context.poison();
            }
            result = combine(result, close);
        }
        if let Some(mut s) = self.selected.take() {
            result = combine(result, s.close());
        }
        for b in &mut self.buffers {
            if let Some(buffer) = b.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if close.is_err() {
                    self.context.poison();
                }
                result = combine(result, close);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
}
impl Drop for PhysicalRing<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// One Context-affine model owner. The literal selected plain INT8, unrotated
/// 32K-window profile is explicit. Other Original formats/options remain separate.
pub struct MtpOriginalInt8<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    max_t: usize,
    slots: usize,
    sizes: [usize; 15],
    physical: Option<Rc<PhysicalRing<'ctx>>>,
    current: Option<MtpInt8Snapshot>,
    failed: bool,
    generation: u64,
}
fn zero_bytes(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
fn checked(c: &Context<'_>, b: &DeviceBuffer<'_>, n: usize) -> Result<u64> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.bytes != n {
        return Err(Error::InvalidQwenShape);
    }
    let h = b.handle.ok_or(Error::ContextPoisoned)?;
    h.validate_projection_extent(n, 4)?;
    Ok(h.qwen_address())
}
fn rows_range(first: usize, rows: usize, max_t: usize) -> Result<()> {
    if !(1..=max_t).contains(&rows)
        || first
            .checked_add(rows)
            .is_none_or(|e| e > MTP_ORIGINAL_MAX_CELLS)
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
fn layout(t: usize) -> Result<(usize, [usize; 15])> {
    if !(1..=8).contains(&t) {
        return Err(Error::InvalidQwenShape);
    }
    let slots = (MTP_ORIGINAL_WINDOW + 4 * t + 64).div_ceil(4);
    Ok((
        slots,
        [
            slots * 2048,
            slots * 2048,
            slots * 64,
            slots * 64,
            65536 * 4,
            t * 2880,
            t * 2048,
            t * 2048,
            t * 24 * 4,
            t * 4 * 4,
            STATUS_WORDS * 4,
            6144 * 4,
            SCRATCH_FLOATS * 4,
            MTP_ORIGINAL_WINDOW * 4,
            16,
        ],
    ))
}
impl Context<'_> {
    pub fn mtp_original_int8(&self, max_t: usize) -> Result<MtpOriginalInt8<'_>> {
        MtpOriginalInt8::new(self, max_t)
    }
}
impl<'ctx> MtpOriginalInt8<'ctx> {
    pub fn planned_device_bytes(max_t: usize) -> Result<usize> {
        Ok(layout(max_t)?.1.into_iter().sum())
    }
    pub fn pinned_host_bytes() -> usize {
        MTP_ORIGINAL_PINNED_HOST_BYTES
    }
    pub fn max_snapshot_payload_bytes() -> usize {
        MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES
    }
    pub fn max_snapshot_metadata_bytes() -> usize {
        std::mem::size_of::<Snapshot>()
            + std::mem::size_of::<Origin>()
            + 8 * std::mem::size_of::<usize>()
            + 65536
                * (std::mem::size_of::<Rc<Page>>()
                    + std::mem::size_of::<Page>()
                    + 2 * std::mem::size_of::<usize>())
    }
    fn new(c: &'ctx Context<'ctx>, max_t: usize) -> Result<Self> {
        let (slots, sizes) = layout(max_t)?;
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        // Refuse placeholders before any host or device owner allocation.
        for ptx in [
            include_bytes!("mtp_original_tail.ptx").as_slice(),
            include_bytes!("mtp_original_kv.ptx").as_slice(),
        ] {
            if ptx.windows(8).any(|w| w == b"UNSEALED") {
                return Err(Error::UnsupportedQwenOperation);
            }
        }
        let needed = sizes
            .into_iter()
            .sum::<usize>()
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes()
            .checked_add(needed)
            .is_none_or(|n| n > c.budget)
            || c.memory_info()?.0 < needed
        {
            return Err(Error::BudgetExceeded);
        }
        let origin = Rc::new(Origin);
        let physical = Rc::new(PhysicalRing {
            context: c,
            origin: origin.clone(),
            sizes,
            buffers: std::array::from_fn(|_| None),
            modules: std::array::from_fn(|_| None),
            mapped: RefCell::new(None),
            selected: None,
            failed: Cell::new(false),
            active: Cell::new(true),
        });
        let mut o = Self {
            context: c,
            origin,
            max_t,
            slots,
            sizes,
            physical: Some(physical),
            current: None,
            failed: false,
            generation: 0,
        };
        let operation = (|| {
            let guard = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                o.physical_mut()?.modules[0] = Some(Module::load(
                    include_bytes!("mtp_original_tail.ptx"),
                    TAIL_ENTRIES,
                )?);
                o.physical_mut()?.modules[1] = Some(Module::load(
                    include_bytes!("mtp_original_kv.ptx"),
                    KV_ENTRIES,
                )?);
                o.physical_mut()?.modules[2] = Some(Module::load(
                    include_bytes!("qsa_native_decode.ptx"),
                    ATTN_ENTRIES,
                )?);
                *o.physical_mut()?.mapped.get_mut() = Some(MappedOwner::new()?);
                if o.physical()?
                    .mapped
                    .borrow()
                    .as_ref()
                    .is_none_or(|m| m.bytes() != MTP_ORIGINAL_PINNED_HOST_BYTES)
                {
                    return Err(Error::InvalidSize);
                }
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                o.poison();
            }
            combine(load, pop)?;
            for (i, n) in sizes.into_iter().enumerate() {
                o.physical_mut()?.buffers[i] = Some(c.allocate(n)?);
            }
            // Real initialized pools; no reader ever names an unwritten logical cell.
            for i in 0..4 {
                o.copy_from_physical(i, &zero_bytes(sizes[i])?)?;
            }
            let mut table = zero_bytes(65536 * 4)?;
            for (p, b) in table.chunks_exact_mut(4).enumerate() {
                b.copy_from_slice(&((p % slots) as i32).to_le_bytes());
            }
            o.copy_from_physical(4, &table)?;
            if c.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    fn physical(&self) -> Result<&PhysicalRing<'ctx>> {
        self.physical.as_deref().ok_or(Error::ContextPoisoned)
    }
    fn physical_mut(&mut self) -> Result<&mut PhysicalRing<'ctx>> {
        Rc::get_mut(self.physical.as_mut().ok_or(Error::ContextPoisoned)?)
            .ok_or(Error::InvalidQwenShape)
    }
    fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.physical()?
            .buffers
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn buffers(&self) -> Result<&[Option<DeviceBuffer<'ctx>>; 15]> {
        Ok(&self.physical()?.buffers)
    }
    fn mapped(&self) -> Result<Ref<'_, MappedOwner>> {
        Ref::filter_map(
            self.physical()?
                .mapped
                .try_borrow()
                .map_err(|_| Error::InvalidQwenShape)?,
            Option::as_ref,
        )
        .map_err(|_| Error::ContextPoisoned)
    }
    fn mapped_mut(&self) -> Result<RefMut<'_, MappedOwner>> {
        RefMut::filter_map(
            self.physical()?
                .mapped
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?,
            Option::as_mut,
        )
        .map_err(|_| Error::ContextPoisoned)
    }
    fn copy_from_physical(&self, i: usize, input: &[u8]) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return s.copy_from(i, 0, input);
            }
        }
        let b = self.buffer(i)?;
        let mut staging = b.staging(input.len())?;
        staging.copy_from_slice(input);
        b.copy_staged(staging, false).map(|_| ())
    }
    pub(crate) fn retain_physical_resources(&self) -> Result<MtpOriginalRingResources<'ctx>> {
        self.validate()?;
        Ok(MtpOriginalRingResources {
            physical: Rc::clone(self.physical.as_ref().ok_or(Error::ContextPoisoned)?),
        })
    }
    pub fn physical_metadata_bytes() -> usize {
        std::mem::size_of::<PhysicalRing<'ctx>>() + 2 * std::mem::size_of::<usize>()
    }

    fn address(&self, i: usize) -> Result<u64> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return Ok(s.span(i, 0, self.sizes[i])?.qwen_address());
            }
        }
        checked(self.context, self.buffer(i)?, self.sizes[i])
    }
    fn sub(&self, i: usize, o: usize, n: usize) -> Result<u64> {
        if let Some(s) = &self.physical()?.selected {
            if s.provides(i) {
                return Ok(s.span(i, o, n)?.qwen_address());
            }
        }
        Ok(self
            .buffer(i)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(self.sizes[i], o, n)?
            .qwen_address())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.physical.as_ref().map_or(0, |p| {
            p.buffers.iter().flatten().map(|b| b.bytes).sum::<usize>()
                + p.selected.as_ref().map_or(0, |s| s.unique_bytes())
        })
    }
    pub fn is_failed(&self) -> bool {
        self.failed
            || self.context.is_poisoned()
            || self.context.handle.is_none()
            || self
                .physical
                .as_ref()
                .is_none_or(|p| p.failed.get() || !p.active.get())
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
    fn validate(&self) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.physical()?.validate_context(self.context)?;
        for i in 0..15 {
            if self
                .physical()?
                .selected
                .as_ref()
                .is_some_and(|s| s.provides(i))
            {
                continue;
            }
            let b = self.buffer(i)?;
            checked(self.context, b, self.sizes[i])?;
            if let Some(s) = &self.physical()?.selected {
                s.reject_state_alias(b)?;
                s.reject_main_alias(b)?;
            }
            for j in 0..i {
                if self
                    .physical()?
                    .selected
                    .as_ref()
                    .is_some_and(|s| s.provides(j))
                {
                    continue;
                }
                let other = self.buffer(j)?;
                if b.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    b.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn external(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        b: &DeviceBuffer<'_>,
        n: usize,
    ) -> Result<u64> {
        let addr = checked(self.context, b, n)?;
        self.reject_state_alias(b)?;
        if self
            .physical()?
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_some()
        {
            let mapped = self.mapped()?;
            let ma = mapped.address(0, MTP_ORIGINAL_PINNED_HOST_BYTES)?;
            if addr < ma + MTP_ORIGINAL_PINNED_HOST_BYTES as u64 && ma < addr + n as u64 {
                return Err(Error::OutputAliasesInput);
            }
        }
        if let Some(s) = &self.physical()?.selected {
            s.reject_main_alias(b)?;
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        w.reject_alias(h, n)?;
        for own in self.buffers()?.iter().flatten() {
            if h.overlaps(n, own.handle.ok_or(Error::ContextPoisoned)?, own.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(addr)
    }
    pub fn empty_snapshot(&self) -> Result<MtpInt8Snapshot> {
        self.validate()?;
        Ok(MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Pages::empty(),
            end: 0,
            checked: std::cell::Cell::new(true),
        })))
    }
    pub fn validate_snapshot(&self, s: &MtpInt8Snapshot) -> Result<()> {
        self.validate()?;
        if !Rc::ptr_eq(&self.origin, &s.0.origin)
            || s.0.end > MTP_ORIGINAL_MAX_CELLS
            || s.0.pages.len() < s.0.end.div_ceil(4)
        {
            return Err(Error::InvalidQwenShape);
        }
        if s.0.checked.get() && snapshot_memo() {
            return Ok(());
        }
        for p in s.0.pages.iter().take(s.0.end.div_ceil(4)) {
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                if p.runs[i].len() != n {
                    return Err(Error::InvalidSize);
                }
            }
        }
        s.0.checked.set(true);
        Ok(())
    }
    fn poison(&mut self) {
        self.failed = true;
        self.current = None;
        if let Some(p) = &self.physical {
            p.failed.set(true);
        }
        self.context.poison();
        self.context.retain_driver();
    }
    fn execute(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        mut commands: Vec<Command>,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let blas = w.blas()?;
        let stream = blas.stream();
        let modules = &self.physical()?.modules;
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.poison();
                w.mark_failed();
                return Err(e);
            }
        };
        // Inputs may be produced on Original default stream. This confirmed dependency
        // precedes the model-owned nonblocking stream, never a guessed ready flag.
        let mut op = self.context.driver.api.synchronize();
        if op.is_ok() {
            for command in &mut commands {
                let result = match command {
                    Command::Kernel {
                        asset,
                        index,
                        grid,
                        block,
                        args,
                    } => modules[*asset]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.launch(*index, *grid, *block, 0, stream, args)
                        }),
                    Command::Copy { dst, src, bytes } => modules[1]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.copy(*dst, *src, *bytes, stream)
                        }),
                };
                if let Err(e) = result {
                    op = Err(e);
                    break;
                }
            }
        }
        let sync = blas.synchronize();
        let pop = g.finish();
        let uncertain = sync.is_err() || pop.is_err();
        if uncertain {
            std::mem::forget(commands);
        }
        if op.is_err() || uncertain {
            self.poison();
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    fn push(
        commands: &mut Vec<Command>,
        asset: usize,
        index: usize,
        grid: [u32; 3],
        block: [u32; 3],
        values: Vec<Arg>,
    ) -> Result<()> {
        commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        commands.push(Command::Kernel {
            asset,
            index,
            grid,
            block,
            args: Arguments::new(values)?,
        });
        Ok(())
    }
    fn finite(&self, commands: &mut Vec<Command>, a: u64, n: usize, status: usize) -> Result<()> {
        Self::push(
            commands,
            0,
            11,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(a),
                Arg::I32(n as i32),
                Arg::U64(self.sub(10, status * 4, 4)?),
            ],
        )
    }
    fn flags(&mut self) -> Result<[u32; STATUS_WORDS]> {
        let b = self.buffer(10)?.copy_to_owned(STATUS_WORDS * 4)?;
        let mut s = [0; STATUS_WORDS];
        for (i, v) in b.chunks_exact(4).enumerate() {
            s[i] = u32::from_le_bytes(v.try_into().map_err(|_| Error::InvalidSize)?);
            if s[i] > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("MTP finite flags"));
            }
        }
        Ok(s)
    }
    /// Restore real immutable host pages, then exact Original modulo ring blocks.
    /// The current witness is invalidated BEFORE any write; valid-end guards prevent
    /// O(1) future-backing pages from incorrectly skipping rematerialization.
    pub fn restore(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        s: &MtpInt8Snapshot,
    ) -> Result<()> {
        self.validate_snapshot(s)?;
        w.validate_context(self.context)?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .current
            .as_ref()
            .is_some_and(|old| Rc::ptr_eq(&old.0, &s.0))
        {
            return Ok(());
        }
        let previous = self.current.take();
        if self.fully_resident()? {
            // Canonical snapshots remain genuine; restore overwritten accepted pages
            // to the same identity cells before publishing the restored witness.
            for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
                if previous.as_ref().is_some_and(|old| {
                    p < old.0.end.div_ceil(4)
                        && old.0.pages.get(p).is_some_and(|x| Rc::ptr_eq(x, page))
                }) {
                    continue;
                }
                let state = self
                    .physical()?
                    .selected
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?;
                for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                    state.copy_from(i, p * n, &page.runs[i])?;
                }
            }
            self.current = Some(s.clone());
            return Ok(());
        }
        let mut mapped = self.mapped_mut()?;
        for (p, page) in s.0.pages.iter().take(s.0.end.div_ceil(4)).enumerate() {
            if previous.as_ref().is_some_and(|old| {
                p < old.0.end.div_ceil(4) && old.0.pages.get(p).is_some_and(|x| Rc::ptr_eq(x, page))
            }) {
                continue;
            }
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                mapped.write(HOST_OFFSETS[i] + p * n, &page.runs[i])?;
            }
        }
        drop(mapped);
        let b1 = s.0.end.div_ceil(4);
        let b0 = b1.saturating_sub(self.slots);
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(8)
            .map_err(|_| Error::HostAllocation)?;
        let mut b = b0;
        while b < b1 {
            let slot = b % self.slots;
            let run = (b1 - b).min(self.slots - slot);
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                commands.push(Command::Copy {
                    dst: self.sub(i, slot * n, run * n)?,
                    src: self.mapped()?.address(HOST_OFFSETS[i] + b * n, run * n)?,
                    bytes: run * n,
                });
            }
            b += run;
        }
        if !commands.is_empty() {
            self.execute(w, commands)?;
        }
        self.current = Some(s.clone());
        Ok(())
    }
    /// Exact attention tail of record_forward(false). Real input+GR has already
    /// produced this opaque mixed owner; no full MLP/head work is performed here.
    pub fn record_kv_only<'loan, 'buffers, 'weights>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        prior: &MtpInt8Snapshot,
        input: &'loan MtpOriginalMixed<'loan, 'buffers>,
        weights: [&'loan DeviceBuffer<'weights>; 3],
    ) -> Result<CompletedMtpKvReplay<'loan, 'ctx, 'buffers, 'weights>> {
        self.validate_snapshot(prior)?;
        w.validate_context(self.context)?;
        rows_range(input.first, input.rows, self.max_t)?;
        if input.first > prior.0.end {
            return Err(Error::InvalidQwenShape);
        }
        let mixed = self.external(w, input.mixed, input.rows * 10240)?;
        let wk = self.external(w, weights[0], 512 * 80 * 34)?;
        let wv = self.external(w, weights[1], 512 * 80 * 34)?;
        let gamma = self.external(w, weights[2], 256 * 4)?;
        let spans = [
            (
                input.mixed.handle.ok_or(Error::ContextPoisoned)?,
                input.mixed.bytes,
            ),
            (
                weights[0].handle.ok_or(Error::ContextPoisoned)?,
                weights[0].bytes,
            ),
            (
                weights[1].handle.ok_or(Error::ContextPoisoned)?,
                weights[1].bytes,
            ),
            (
                weights[2].handle.ok_or(Error::ContextPoisoned)?,
                weights[2].bytes,
            ),
        ];
        for (i, (a, an)) in spans.iter().enumerate() {
            for (b, bn) in spans.iter().take(i) {
                let exact = a.qwen_address() == b.qwen_address() && an == bn;
                if !exact && a.overlaps(*an, *b, *bn) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::InvalidQwenShape)?;
        let end = input.first + input.rows;
        let n_pages = end.div_ceil(4);
        let first_page = input.first / 4;
        // All new host ownership is fallibly allocated before the first command.
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(n_pages)
            .map_err(|_| Error::HostAllocation)?;
        for page in prior.0.pages.iter().take(first_page) {
            pages.push(page.clone());
        }
        let mut changed = Vec::new();
        changed
            .try_reserve_exact(n_pages - first_page)
            .map_err(|_| Error::HostAllocation)?;
        for p in first_page..n_pages {
            let mut runs: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                runs[i] = zero_bytes(n)?;
                if let Some(old) = prior.0.pages.get(p) {
                    runs[i].copy_from_slice(&old.runs[i]);
                }
            }
            changed.push(runs);
        }
        let mut pos = zero_bytes(self.sizes[8])?;
        let mut steps = zero_bytes(self.sizes[9])?;
        for t in 0..input.rows {
            let p = input.first + t;
            for h in 0..24 {
                pos[(t * 24 + h) * 4..(t * 24 + h + 1) * 4]
                    .copy_from_slice(&(p as i32).to_le_bytes());
            }
            for (i, v) in [p, p + 1, (p + 1) / 4, p + 1].into_iter().enumerate() {
                steps[(t * 4 + i) * 4..(t * 4 + i + 1) * 4]
                    .copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        // The real mixed producer supplies the rewind position. Restoring the
        // longer prior's ring would keep future blocks after a shorter replay.
        // This private prefix is bounded by that genuine prior, never caller-minted.
        let replay_prior = if input.first == prior.0.end {
            prior.clone()
        } else {
            MtpInt8Snapshot(Rc::new(Snapshot {
                origin: prior.0.origin.clone(),
                pages: prior.0.pages.clone(),
                end: input.first,
                checked: std::cell::Cell::new(prior.0.checked.get()),
            }))
        };
        self.restore(w, &replay_prior)?;
        self.copy_from_physical(8, &pos)?;
        self.copy_from_physical(9, &steps)?;
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(32 + input.rows * 5)
            .map_err(|_| Error::HostAllocation)?;
        self.finite(&mut commands, mixed, input.rows * 2560, 0)?;
        Self::push(
            &mut commands,
            0,
            0,
            [(input.rows * 2560).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(mixed),
                Arg::U64(self.address(5)?),
                Arg::I32((input.rows * 2560) as i32),
            ],
        )?;
        Self::push(
            &mut commands,
            0,
            12,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(5)?),
                Arg::I32((input.rows * 80) as i32),
                Arg::U64(self.sub(10, 4, 4)?),
            ],
        )?;
        for (weight, out, status) in [(wk, 6, 2), (wv, 7, 3)] {
            Self::push(
                &mut commands,
                0,
                input.rows,
                [512, 1, 1],
                [32, 4, 1],
                vec![
                    Arg::U64(weight),
                    Arg::U64(self.address(5)?),
                    Arg::U64(self.address(out)?),
                    Arg::I32(2560),
                    Arg::I32(512),
                ],
            )?;
            self.finite(&mut commands, self.address(out)?, input.rows * 512, status)?;
        }
        for t in 0..input.rows {
            let k = self.sub(6, t * 2048, 2048)?;
            Self::push(
                &mut commands,
                0,
                9,
                [2, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::U64(k),
                    Arg::U64(gamma),
                    Arg::U64(k),
                    Arg::I32(256),
                    Arg::F32(1.0e-6),
                ],
            )?;
            self.finite(&mut commands, k, 512, 4 + 2 * t)?;
            Self::push(
                &mut commands,
                0,
                10,
                [1, 2, 1],
                [128, 1, 1],
                vec![
                    Arg::U64(k),
                    Arg::U64(k),
                    Arg::I32(2),
                    Arg::I32(256),
                    Arg::F32(crate::qsa_index_ffi::theta()),
                    Arg::U64(self.sub(8, t * 96, 8)?),
                ],
            )?;
            self.finite(&mut commands, k, 512, 5 + 2 * t)?;
        }
        // First failed upstream full scan/quant wins. No host/ring write before
        // successful numeric admission of all real K/V rows.
        self.execute(w, commands)?;
        let flags = self.flags()?;
        for (i, v) in flags.iter().enumerate().take(4 + 2 * input.rows) {
            if *v != 0 {
                return Err(if i == 1 {
                    Error::InvalidQ8Activation
                } else {
                    Error::NonFiniteMmqOutput("mtp-kv-only")
                });
            }
        }
        let mut append = Vec::new();
        append
            .try_reserve_exact(input.rows * 2)
            .map_err(|_| Error::HostAllocation)?;
        let host = self.host_addresses()?;
        for t in 0..input.rows {
            Self::push(
                &mut append,
                1,
                0,
                [2, 4, 2],
                [64, 1, 1],
                vec![
                    Arg::U64(self.address(0)?),
                    Arg::U64(self.address(1)?),
                    Arg::U64(self.address(2)?),
                    Arg::U64(self.address(3)?),
                    Arg::U64(self.address(4)?),
                    Arg::U64(self.sub(9, t * 16, 16)?),
                    Arg::U64(self.sub(6, t * 2048, 2048)?),
                    Arg::U64(self.sub(7, t * 2048, 2048)?),
                    Arg::I32(2),
                    Arg::I32(256),
                    Arg::I32(4),
                    Arg::U64(host[0]),
                    Arg::U64(host[1]),
                    Arg::U64(host[2]),
                    Arg::U64(host[3]),
                ],
            )?;
        }
        Self::push(
            &mut append,
            1,
            3,
            [64, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::I32((self.slots * 32) as i32),
                Arg::U64(self.sub(10, (4 + 2 * self.max_t) * 4, 4)?),
            ],
        )?;
        self.current = None; // source pages and resident ring mutate only after invalidation
        self.execute(w, append)?;
        if self.flags()?[4 + 2 * self.max_t] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-scale"));
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            self.read_encoded_page(p + first_page, runs)?;
        }
        for runs in changed {
            pages.push(Rc::new(Page {
                runs: runs.map(Vec::into_boxed_slice),
            }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: self.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        self.current = Some(snapshot.clone());
        self.generation = generation;
        Ok(CompletedMtpKvReplay {
            owner: self,
            snapshot,
            _mixed: input,
            _weights: weights,
            first: input.first,
            rows: input.rows,
        })
    }
    /// Literal Original dense-window INT8 split-K attention. No selected index,
    /// clock resolver, prompt MMA or F16 intermediate pool stands in for the ring.
    pub fn attend<'loan, 'buffers>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        snapshot: &'loan MtpInt8Snapshot,
        position: usize,
        query: &'loan MtpOriginalQuery<'loan, 'buffers>,
    ) -> Result<CompletedMtpAttention<'loan, 'ctx, 'buffers>> {
        self.validate_snapshot(snapshot)?;
        w.validate_context(self.context)?;
        if position >= snapshot.0.end {
            return Err(Error::InvalidQwenShape);
        }
        // Snapshot may contain the whole verified suffix. Its ring's extra4*S+64
        // cells cover every legal earlier query in that same completed replay.
        let b1 = snapshot.0.end.div_ceil(4);
        let oldest = (position + 1).saturating_sub(MTP_ORIGINAL_WINDOW);
        if oldest / 4 < b1.saturating_sub(self.slots) {
            return Err(Error::InvalidQwenShape);
        }
        let q = self.external(w, query.query, 24576)?;
        self.restore(w, snapshot)?;
        self.copy_from_physical(10, &[0; STATUS_WORDS * 4])?;
        let mut steps = [0u8; 16];
        for (i, v) in [position, position + 1, (position + 1) / 4, position + 1]
            .into_iter()
            .enumerate()
        {
            steps[i * 4..i * 4 + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
        self.copy_from_physical(14, &steps)?;
        let mut admission = Vec::new();
        self.finite(&mut admission, q, 6144, 0)?;
        self.execute(w, admission)?;
        if self.flags()?[0] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-query"));
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(4)
            .map_err(|_| Error::HostAllocation)?;
        Self::push(
            &mut commands,
            1,
            2,
            [8, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(self.address(14)?),
                Arg::I32(32768),
                Arg::U64(self.address(13)?),
                Arg::I64(32768),
            ],
        )?;
        let pa = self.address(12)?;
        let pm = self.sub(12, CHUNKS * 24 * 256 * 4, CHUNKS * 24 * 4)?;
        let pl = self.sub(12, CHUNKS * 24 * 257 * 4, CHUNKS * 24 * 4)?;
        Self::push(
            &mut commands,
            2,
            1,
            [CHUNKS as u32, 2, 1],
            [256, 1, 1],
            vec![
                Arg::U64(q),
                Arg::U64(self.address(0)?),
                Arg::U64(self.address(1)?),
                Arg::U64(self.address(2)?),
                Arg::U64(self.address(3)?),
                Arg::U64(self.address(4)?),
                Arg::U64(self.address(13)?),
                Arg::U64(self.address(14)?),
                Arg::I32(2),
                Arg::I32(4),
                Arg::F32(1.0 / 16.0),
                Arg::U64(pa),
                Arg::U64(pm),
                Arg::U64(pl),
                Arg::I32(CHUNKS as i32),
                Arg::I32(32768),
                Arg::I64(SCRATCH_FLOATS as i64),
            ],
        )?;
        Self::push(
            &mut commands,
            2,
            2,
            [24, 1, 1],
            [256, 1, 1],
            vec![
                Arg::U64(pa),
                Arg::U64(pm),
                Arg::U64(pl),
                Arg::I32(CHUNKS as i32),
                Arg::U64(self.address(11)?),
                Arg::I64(SCRATCH_FLOATS as i64),
            ],
        )?;
        self.finite(&mut commands, self.address(11)?, 6144, 1)?;
        self.execute(w, commands)?;
        if self.flags()?[1] != 0 {
            return Err(Error::NonFiniteMmqOutput("mtp-int8-attention"));
        }
        Ok(CompletedMtpAttention {
            owner: self,
            _snapshot: snapshot,
            _query: query,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.current = None;
        let Some(mut physical) = self.physical.take() else {
            return Ok(());
        };
        physical.active.set(false);
        // Explicit close requires graph retirement first. Dropping this logical
        // ring never frees allocations retained by a real graph resource token.
        if Rc::strong_count(&physical) != 1 {
            return Err(Error::InvalidQwenShape);
        }
        Rc::get_mut(&mut physical)
            .ok_or(Error::InvalidQwenShape)?
            .close_inner()
    }
}
impl Drop for MtpOriginalInt8<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

impl<'ctx> MtpOriginalInt8<'ctx> {
    fn new_original_state(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        main: Rc<DeviceBuffer<'ctx>>,
        spans: [(usize, usize); 7],
        prepared: ring_state::PreparedState<'ctx>,
    ) -> Result<Self> {
        let (slots, sizes) = layout(max_t)?;
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        for ptx in [
            include_bytes!("mtp_original_tail.ptx").as_slice(),
            include_bytes!("mtp_original_kv.ptx").as_slice(),
            include_bytes!("qsa_native_decode.ptx").as_slice(),
        ] {
            if ptx.windows(8).any(|w| w == b"UNSEALED") {
                return Err(Error::UnsupportedQwenOperation);
            }
        }
        let origin = Rc::new(Origin);
        let physical = Rc::new(PhysicalRing {
            context: c,
            origin: origin.clone(),
            sizes,
            buffers: std::array::from_fn(|_| None),
            modules: std::array::from_fn(|_| None),
            mapped: RefCell::new(None),
            selected: None,
            failed: Cell::new(false),
            active: Cell::new(true),
        });
        let mut o = Self {
            context: c,
            origin,
            max_t,
            slots,
            sizes,
            physical: Some(physical),
            current: None,
            failed: false,
            generation: 0,
        };
        let op = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                for (i, (ptx, entries)) in [
                    (
                        include_bytes!("mtp_original_tail.ptx").as_slice(),
                        TAIL_ENTRIES,
                    ),
                    (include_bytes!("mtp_original_kv.ptx").as_slice(), KV_ENTRIES),
                    (
                        include_bytes!("qsa_native_decode.ptx").as_slice(),
                        ATTN_ENTRIES,
                    ),
                ]
                .into_iter()
                .enumerate()
                {
                    o.physical_mut()?.modules[i] = Some(Module::load(ptx, entries)?);
                }
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err() {
                o.poison();
            }
            combine(load, pop)?;
            let (selected, mapped) = ring_state::Selected::from_prepared(prepared, main, spans)?;
            if selected.layout.resident {
                o.slots = 65536;
                for (i, n) in [134217728, 134217728, 4194304, 4194304, 262144]
                    .into_iter()
                    .enumerate()
                {
                    o.sizes[i] = n;
                    o.physical_mut()?.sizes[i] = n;
                }
            }
            o.physical_mut()?.selected = Some(selected);
            *o.physical_mut()?.mapped.get_mut() = mapped;
            let extras = o
                .sizes
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !matches!(i,0..=9|12..=14))
                .try_fold(0usize, |a, (_, n)| {
                    a.checked_add(n).ok_or(Error::BudgetExceeded)
                })?;
            let need = extras.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
            if c.allocated_bytes()
                .checked_add(need)
                .is_none_or(|n| n > c.budget)
                || c.memory_info()?.0 < need
            {
                return Err(Error::BudgetExceeded);
            }
            for (i, n) in o.sizes.into_iter().enumerate() {
                if !matches!(i,0..=9|12..=14) {
                    o.physical_mut()?.buffers[i] = Some(c.allocate(n)?);
                }
            }
            o.validate()?;
            if c.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = op {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn fully_resident(&self) -> Result<bool> {
        self.validate()?;
        Ok(self
            .physical()?
            .selected
            .as_ref()
            .is_some_and(|s| s.layout.resident))
    }
    pub fn actual_pinned_host_bytes(&self) -> Result<usize> {
        let p = self.physical()?;
        let m = p.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Ok((if p.selected.is_some() { 116 } else { 0 }) + m.as_ref().map_or(0, MappedOwner::bytes))
    }
    fn host_addresses(&self) -> Result<[u64; 4]> {
        if self.fully_resident()? {
            return Ok([0; 4]);
        }
        let mapped = self.mapped()?;
        let mut a = [0; 4];
        for (i, n) in HOST_RUNS.into_iter().enumerate() {
            a[i] = mapped.address(HOST_OFFSETS[i], n)?;
        }
        Ok(a)
    }
    fn read_encoded_page(&self, page: usize, runs: &mut [Vec<u8>; 4]) -> Result<()> {
        if self.fully_resident()? {
            return self
                .physical()?
                .selected
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .read_page(page, runs);
        }
        let mapped = self.mapped()?;
        for (i, n) in PAGE_BYTES.into_iter().enumerate() {
            if runs[i].len() != n {
                return Err(Error::InvalidSize);
            }
            mapped.read_into(HOST_OFFSETS[i] + page * n, &mut runs[i])?;
        }
        Ok(())
    }
    fn validate_original_main(&self, main: &Rc<DeviceBuffer<'ctx>>) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            if !s.same_main(main) {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }
    fn reject_state_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        if let Some(s) = &self.physical()?.selected {
            s.reject_state_alias(b)?;
        }
        Ok(())
    }
    /// State+retained diagnostic owners only; main bank is counted by paired layout.
    pub fn planned_original_state_device_bytes(
        max_t: usize,
        fully_resident: bool,
    ) -> Result<usize> {
        let (_, sizes) = layout(max_t)?;
        sizes
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !matches!(i,0..=9|12..=14))
            .try_fold(
                ring_state::StateLayout::new(max_t, fully_resident)?.bytes,
                |a, (_, n)| a.checked_add(n).ok_or(Error::InvalidSize),
            )
    }
}

#[cfg(test)]
mod pages_tests {
    use super::*;

    fn page(tag: u8) -> Rc<Page> {
        Rc::new(Page { runs: std::array::from_fn(|_| vec![tag].into_boxed_slice()) })
    }
    fn tags(pages: &Pages) -> Vec<u8> {
        pages.iter().map(|p| p.runs[0][0]).collect()
    }

    #[test]
    fn a_page_list_reads_like_the_vector_it_was_built_from() {
        for n in [0usize, 1, 255, 256, 257, 511, 512, 513, 1000] {
            let v: Vec<Rc<Page>> = (0..n).map(|i| page(i as u8)).collect();
            let pages = Pages::from_vec(v.clone());
            assert_eq!(pages.len(), n);
            assert_eq!(tags(&pages), (0..n).map(|i| i as u8).collect::<Vec<_>>());
            for i in 0..n {
                assert!(Rc::ptr_eq(pages.get(i).unwrap(), &v[i]));
            }
            assert!(pages.get(n).is_none());
        }
    }

    #[test]
    fn with_tail_keeps_the_prefix_replaces_the_rest_and_shares_whole_chunks() {
        let v: Vec<Rc<Page>> = (0..1000).map(|i| page(i as u8)).collect();
        let base = Pages::from_vec(v.clone());
        for keep in [0usize, 1, 255, 256, 257, 512, 700, 999, 1000] {
            let tail: Vec<Rc<Page>> = (0..5).map(|i| page(200 + i)).collect();
            let next = base.with_tail(keep, tail.clone());
            assert_eq!(next.len(), keep + 5);
            for i in 0..keep {
                assert!(Rc::ptr_eq(next.get(i).unwrap(), &v[i]), "keep {keep} page {i}");
            }
            for (i, t) in tail.iter().enumerate() {
                assert!(Rc::ptr_eq(next.get(keep + i).unwrap(), t));
            }
            assert!(next.get(keep + 5).is_none());
            for c in 0..keep / PAGES_PER_CHUNK {
                assert!(Rc::ptr_eq(&next.chunks[c], &base.chunks[c]), "chunk {c} shared at keep {keep}");
            }
        }
        // a base is unchanged by the snapshots made from it
        assert_eq!(base.len(), 1000);
        assert_eq!(tags(&base), (0..1000).map(|i| i as u8).collect::<Vec<_>>());
    }
}
