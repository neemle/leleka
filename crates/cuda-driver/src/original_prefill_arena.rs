//! Physical backing for Original prefill's common/aliased scratch spans.
//! Subspans never become owning DeviceBuffers and are never independently freed.
//! A whole prompt-row lease is exclusive; producers must carry it to their
//! drained output product. Allocation and a lease alone certify no model state.
use crate::original_expert_cache::OriginalCachePrefix;
use crate::original_prefill_layout::{OriginalPrefillLayout, PrefillLayoutOptions, PrefillPhase};
use crate::{Context, DeviceBuffer, Error, Result, ffi};

#[derive(Clone, Copy, Debug)]
pub(crate) enum OriginalPromptSpan {
    R,
    PleEmbedding,
    GrRS,
    XHigh,
    XLow,
    Lo,
    LoHigh,
    LoLow,
    Gated,
    Mixed,
    MixedHigh,
    MixedLow,
    MixedHalf,
    Inject,
    Block,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum OriginalPleSpan {
    Key,
    Qn,
    Gated,
    Value,
    Gate,
    PackedEmbedding,
    PackedEmbeddingLow,
}

enum Backing<'loan, 'ctx> {
    Owned(DeviceBuffer<'ctx>),
    Borrowed(&'loan mut DeviceBuffer<'ctx>),
}
impl<'loan, 'ctx> Backing<'loan, 'ctx> {
    fn buffer(&self) -> &DeviceBuffer<'ctx> {
        match self {
            Self::Owned(buffer) => buffer,
            Self::Borrowed(buffer) => buffer,
        }
    }
}

pub struct OriginalPrefillArena<'loan, 'ctx> {
    context: &'ctx Context<'ctx>,
    backing: Backing<'loan, 'ctx>,
    offset: usize,
    bytes: usize,
    layout: OriginalPrefillLayout,
    kv_owned: Option<DeviceBuffer<'ctx>>,
    bf16x2: bool,
    failed: bool,
    cache_prefix: Option<OriginalCachePrefix<'loan>>,
}

/// Identity of one genuine exclusive row lease. This is not a numerical,
/// completion, binding or transaction certificate; only actual begin_rows mints it.
#[derive(Clone)]
pub struct OriginalPromptLeaseIdentity(std::rc::Rc<()>);
impl OriginalPromptLeaseIdentity {
    pub fn same_lease(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.0, &other.0)
    }
    /// One pointer in Rows plus the actual Rc strong/weak header; clones do not
    /// allocate. Root's host phase ledger must include this per live row lease.
    pub const fn metadata_bytes() -> usize {
        3 * std::mem::size_of::<usize>()
    }
}

pub struct OriginalPromptRows<'arena, 'loan, 'ctx> {
    arena: &'arena mut OriginalPrefillArena<'loan, 'ctx>,
    rows: usize,
    identity: OriginalPromptLeaseIdentity,
    // Not a completion certificate: unfinished producers poison on Drop.
    drained: bool,
}

impl<'ctx> Context<'ctx> {
    pub fn original_prefill_arena(
        &'ctx self,
        options: PrefillLayoutOptions,
    ) -> Result<OriginalPrefillArena<'ctx, 'ctx>> {
        let layout = options.carve()?;
        let total = layout.borrowed_bytes.checked_add(layout.separately_owned_bytes).ok_or(Error::BudgetExceeded)?;
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.allocated_bytes().checked_add(total).is_none_or(|n| n > self.budget) || self.memory_info()?.0 < total {
            return Err(Error::BudgetExceeded);
        }
        let buffer = self.allocate(layout.borrowed_bytes)?;
        let kv_owned = self.allocate_separately_owned(layout.separately_owned_bytes)?;
        Ok(OriginalPrefillArena {
            context: self,
            backing: Backing::Owned(buffer),
            offset: 0,
            bytes: layout.borrowed_bytes,
            layout,
            kv_owned,
            bf16x2: options.bf16x2,
            failed: false,
            cache_prefix: None,
        })
    }
}

impl<'ctx> Context<'ctx> {
    /// The allocation of the bytes the arena owns beside its (possibly lent) backing, if any.
    fn allocate_separately_owned(&'ctx self, bytes: usize) -> Result<Option<DeviceBuffer<'ctx>>> {
        if bytes == 0 { Ok(None) } else { Ok(Some(self.allocate(bytes)?)) }
    }
}

fn validate_tail_span(buffer: &DeviceBuffer<'_>, offset: usize, bytes: usize) -> Result<()> {
    buffer
        .handle
        .ok_or(Error::ContextPoisoned)?
        .checked_subspan(buffer.bytes, offset, bytes)?
        .validate_projection_extent(bytes, 256)?;
    Ok(())
}

impl<'loan, 'ctx> OriginalPrefillArena<'loan, 'ctx> {
    /// Called only by the physical expert-arena tail loan. The mutable backing
    /// borrow prevents freeing or refilling the lent bytes before this owner ends.
    pub(crate) fn from_cache_tail(
        buffer: &'loan mut DeviceBuffer<'ctx>,
        offset: usize,
        bytes: usize,
        options: PrefillLayoutOptions,
        prefix: OriginalCachePrefix<'loan>,
    ) -> Result<Self> {
        let context = buffer.context;
        let layout = options.carve()?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if layout.borrowed_bytes > bytes || layout.source_bytes_needed > bytes {
            return Err(Error::BudgetExceeded);
        }
        validate_tail_span(buffer, offset, bytes)?;
        let kv_owned = context.allocate_separately_owned(layout.separately_owned_bytes)?;
        Ok(Self {
            context,
            backing: Backing::Borrowed(buffer),
            offset,
            bytes,
            layout,
            kv_owned,
            bf16x2: options.bf16x2,
            failed: false,
            cache_prefix: Some(prefix),
        })
    }
    pub fn capacity(&self) -> usize {
        self.layout.capacity
    }
    pub fn physically_owned_bytes(&self) -> usize {
        let base = match &self.backing {
            Backing::Owned(_) => self.bytes,
            Backing::Borrowed(_) => 0,
        };
        base + self.kv_owned.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn borrowed_cache_bytes(&self) -> usize {
        match &self.backing {
            Backing::Borrowed(_) => self.bytes,
            Backing::Owned(_) => 0,
        }
    }
    pub fn begin_rows(&mut self, rows: usize) -> Result<OriginalPromptRows<'_, 'loan, 'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if rows == 0 || rows > self.layout.capacity {
            return Err(Error::InvalidQwenShape);
        }
        let b = self.backing.buffer();
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, self.offset, self.bytes)?;
        Ok(OriginalPromptRows {
            arena: self,
            rows,
            identity: OriginalPromptLeaseIdentity(std::rc::Rc::new(())),
            drained: false,
        })
    }
}

impl<'arena, 'loan, 'ctx> OriginalPromptRows<'arena, 'loan, 'ctx> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn lease_identity(&self) -> OriginalPromptLeaseIdentity {
        self.identity.clone()
    }
    pub fn capacity(&self) -> usize {
        self.arena.layout.capacity
    }
    pub(crate) fn context(&self) -> &'ctx Context<'ctx> {
        self.arena.context
    }
    pub(crate) fn is_failed(&self) -> bool {
        self.arena.failed || self.arena.context.is_poisoned()
    }
    pub(crate) fn mark_failed(&mut self) {
        self.arena.failed = true;
        self.arena.context.poisoned.set(true);
    }
    /// Actual prefill cache hit from the unlent prefix of the very allocation
    /// backing this row lease. The lent scratch range can never be read as a
    /// resident expert. This remains a private nonowning driver handle.
    pub(crate) fn cache_expert_span(&self, layer: usize, expert: usize) -> Result<Option<(ffi::BufferHandle, usize)>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let Some(prefix) = self.arena.cache_prefix.as_ref() else {
            return Ok(None);
        };
        let Some((offset, bytes)) = prefix.completed_slot_span(layer, expert)? else {
            return Ok(None);
        };
        if offset.checked_add(bytes).is_none_or(|end| end > self.arena.offset) {
            return Err(Error::OutputAliasesInput);
        }
        let b = self.arena.backing.buffer();
        Ok(Some((b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, bytes)?, bytes)))
    }
    pub(crate) fn common_span(&self, role: OriginalPromptSpan) -> Result<(ffi::BufferHandle, usize)> {
        let name = match role {
            OriginalPromptSpan::R => "R",
            OriginalPromptSpan::PleEmbedding => "ple_emb",
            OriginalPromptSpan::GrRS => "grs",
            OriginalPromptSpan::XHigh => "xn16",
            OriginalPromptSpan::XLow => "xn16_lo",
            OriginalPromptSpan::Lo => "lo",
            OriginalPromptSpan::LoHigh => "lo16",
            OriginalPromptSpan::LoLow => "lo16_lo",
            OriginalPromptSpan::Gated => "gated",
            OriginalPromptSpan::Mixed => "mixed",
            OriginalPromptSpan::MixedHigh => "mixed_bf",
            OriginalPromptSpan::MixedLow => "mixed_bf_lo",
            OriginalPromptSpan::MixedHalf => "mixed_h",
            OriginalPromptSpan::Inject => "inj",
            OriginalPromptSpan::Block => "bo",
        };
        self.span(PrefillPhase::Common, name)
    }
    /// Literal stage_dev slots in this real exclusive prompt arena. No owning
    /// device view is fabricated and the whole row lease outlives both streams.
    pub(crate) fn copy_ring_slots(&self) -> Result<usize> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let count = self.arena.layout.ring_slots;
        if !(8..=512).contains(&count) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(count)
    }
    pub(crate) fn copy_ring_span(&self, index: usize) -> Result<(ffi::BufferHandle, usize)> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let span = self.arena.layout.staging_span(index).ok_or(Error::InvalidQwenShape)?;
        if span.name != "stage_dev" || span.phase != PrefillPhase::Common {
            return Err(Error::InvalidQwenShape);
        }
        let b = self.arena.backing.buffer();
        let offset = self.arena.offset.checked_add(span.offset).ok_or(Error::InvalidSize)?;
        let handle = b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, span.bytes)?;
        handle.validate_projection_extent(span.bytes, 256)?;
        Ok((handle, span.bytes))
    }
    /// Genuine unused shared region after final physical R, borrowed from
    /// this exclusive actual row lease. No second region allocation or owner.
    pub(crate) fn draft_kv_region(&self) -> Result<(ffi::BufferHandle, usize)> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let bytes = self.arena.layout.shared_region_bytes;
        let offset = self.arena.offset.checked_add(self.arena.layout.shared_region_offset).ok_or(Error::InvalidSize)?;
        let b = self.arena.backing.buffer();
        let h = b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, bytes)?;
        h.validate_projection_extent(bytes, 256)?;
        Ok((h, bytes))
    }
    pub(crate) fn ple_subbatch_capacity(&self) -> Result<usize> {
        // Literal prefill.cpp PLE SB = min(T, region_bytes/per_token).
        let per_token = (3 * 10240 + 2560 + 4) * 4 + 2560 * if self.arena.bf16x2 { 4 } else { 2 } + 4096;
        let capacity = self.rows.min(self.arena.layout.shared_region_bytes / per_token);
        if capacity == 0 {
            return Err(Error::BudgetExceeded);
        }
        Ok(capacity)
    }
    pub(crate) fn ple_span(&self, role: OriginalPleSpan, rows: usize) -> Result<(ffi::BufferHandle, usize)> {
        self.check_ple_request(role, rows)?;
        let (offset, bytes) = ple_extent(role, rows, self.arena.layout.shared_region_offset)?;
        self.ple_handle(offset, bytes)
    }
    fn check_ple_request(&self, role: OriginalPleSpan, rows: usize) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if rows == 0 || rows > self.ple_subbatch_capacity()? {
            return Err(Error::InvalidQwenShape);
        }
        if matches!(role, OriginalPleSpan::PackedEmbeddingLow) && !self.arena.bf16x2 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// The `bytes` at region-relative `offset`, inside the shared region and the backing buffer.
    fn ple_handle(&self, offset: usize, bytes: usize) -> Result<(ffi::BufferHandle, usize)> {
        let end = offset.checked_add(bytes).ok_or(Error::InvalidSize)?;
        let limit = self
            .arena
            .layout
            .shared_region_offset
            .checked_add(self.arena.layout.shared_region_bytes)
            .ok_or(Error::InvalidSize)?;
        if end > limit {
            return Err(Error::BudgetExceeded);
        }
        let b = self.arena.backing.buffer();
        let offset = self.arena.offset.checked_add(offset).ok_or(Error::InvalidSize)?;
        let handle = b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, bytes)?;
        handle.validate_projection_extent(bytes, 256)?;
        Ok((handle, bytes))
    }
    pub(crate) fn span(&self, phase: PrefillPhase, name: &str) -> Result<(ffi::BufferHandle, usize)> {
        if self.arena.failed || self.arena.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let span = self.arena.layout.span(phase, name).ok_or(Error::InvalidQwenShape)?;
        let b = self.arena.backing.buffer();
        let offset = self.arena.offset.checked_add(span.offset).ok_or(Error::InvalidSize)?;
        let handle = b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, span.bytes)?;
        handle.validate_projection_extent(span.bytes, 256)?;
        Ok((handle, span.bytes))
    }
    /// Scope teardown drains outstanding work before unlocking the storage.
    /// This is not finite-output/model/session publication; those remain with
    /// the actual producing phase product. Explicit Original streams are still
    /// required for source-equivalent stream ordering at the caller seam.
    pub(crate) fn drain(&mut self) -> Result<()> {
        if self.drained {
            return Ok(());
        }
        // deferred guard words (LELEKA_PREFILL_DEFER_GUARDS) are looked at before anything leaves the device
        if let Err(e) = crate::deferred_status::resolve(self.arena.context) {
            self.arena.failed = true;
            return Err(e);
        }
        let result = self.arena.context.synchronize();
        if result.is_err() {
            self.arena.failed = true;
        }
        self.drained = result.is_ok();
        result
    }
}
impl Drop for OriginalPromptRows<'_, '_, '_> {
    fn drop(&mut self) {
        if !self.drained && self.drain().is_err() {
            self.arena.failed = true;
        }
    }
}

const PLE_SHAPES: [(OriginalPleSpan, usize, usize); 7] = [
    (OriginalPleSpan::Key, 10240, 4),
    (OriginalPleSpan::Qn, 10240, 4),
    (OriginalPleSpan::Gated, 10240, 4),
    (OriginalPleSpan::Value, 2560, 4),
    (OriginalPleSpan::Gate, 4, 4),
    (OriginalPleSpan::PackedEmbedding, 2560, 2),
    (OriginalPleSpan::PackedEmbeddingLow, 2560, 2),
];

/// `(offset, bytes)` of the `role` span for `rows` rows in the carve that starts at `start`.
fn ple_extent(role: OriginalPleSpan, rows: usize, start: usize) -> Result<(usize, usize)> {
    let mut offset = start;
    for (candidate, columns, width) in PLE_SHAPES {
        let bytes = rows.checked_mul(columns).and_then(|n| n.checked_mul(width)).ok_or(Error::InvalidSize)?;
        if std::mem::discriminant(&candidate) == std::mem::discriminant(&role) {
            return Ok((offset, bytes));
        }
        // Original local carve_f adds only255, unlike global Alloc::take.
        offset =
            offset.checked_add(bytes.checked_add(255).ok_or(Error::InvalidSize)? & !255).ok_or(Error::InvalidSize)?;
    }
    Err(Error::InvalidQwenShape)
}
