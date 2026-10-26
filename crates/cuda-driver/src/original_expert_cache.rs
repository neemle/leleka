//! Physical Rust port of ExpertCache: one zeroed contiguous allocation,
//! no-eviction admission, registered immutable source fills on the real default
//! stream, and an exclusive prefill loan from the actual allocation's tail.
//! A table entry alone never certifies copied bytes or a completed refill.
use crate::original_expert_slots::OriginalExpertSlots;
use crate::original_prefill_arena::OriginalPrefillArena;
use crate::original_prefill_layout::PrefillLayoutOptions;
use crate::{Context, DeviceBuffer, Error, MappedExpertBank, Result, api, combine, ffi};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Empty,
    Queued,
    Filled,
    NeedsRefill,
}
enum RetainedFill<'ctx> {
    Mapped {
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    },
    File(crate::OriginalFileExpertBlob<'ctx>),
}
/// Immutable residency of the unlent prefix, borrowed alongside the actual
/// mutable allocation. A loan still allows Original prefill cache hits in that
/// prefix, while every lent slot is a miss until its genuine refill completes.
pub(crate) struct OriginalCachePrefix<'loan> {
    table: &'loan OriginalExpertSlots,
    states: &'loan [State],
}
impl OriginalCachePrefix<'_> {
    pub(crate) fn completed_slot_span(
        &self,
        layer: usize,
        expert: usize,
    ) -> Result<Option<(usize, usize)>> {
        let slot = self.table.slot_of(layer, expert);
        if slot < 0 {
            return Ok(None);
        }
        let slot = slot as usize;
        if self.states.get(slot) != Some(&State::Filled) {
            return Ok(None);
        }
        Ok(Some(self.table.slot_span(slot)?))
    }
}
pub struct OriginalExpertCache<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    table: OriginalExpertSlots,
    api: Option<api::AsyncApi>,
    states: Vec<State>,
    owners: Vec<Option<(usize, usize)>>,
    pending: Vec<RetainedFill<'ctx>>,
    file_source_digest: Option<[u8; 32]>,
    fills: u64,
    attempted: bool,
    failed: bool,
    /// The adaptive tier's own non-blocking stream (generate.cpp `adapt_stream`) and the completion event of
    /// its last batch (`adapt_ev`); created on the first swap.
    swap_stream: Option<api::Stream>,
    /// Non-blocking stream of `fill_slot_queued_async` (the lent-slot refill): its copies do not order the legacy default
    /// stream's other users behind them; `sync_queued` waits for it as well.
    fill_stream: Option<api::Stream>,
    swap_event: Option<api::Event>,
    /// Slots whose swap copy is queued on `swap_stream`, with the retained sources they read.
    swapping: Vec<usize>,
    swap_sources: Vec<RetainedFill<'ctx>>,
    swap_armed: bool,
    swaps: u64,
}

impl<'ctx> Context<'ctx> {
    pub fn original_expert_cache_uniform(
        &'ctx self,
        slots: usize,
        layers: usize,
        experts: usize,
        blob_bytes: usize,
    ) -> Result<OriginalExpertCache<'ctx>> {
        OriginalExpertCache::open(
            self,
            OriginalExpertSlots::uniform(slots, layers, experts, blob_bytes)?,
        )
    }
    pub fn original_expert_cache_sized(
        &'ctx self,
        slot_bytes: &[usize],
        layers: usize,
        experts: usize,
    ) -> Result<OriginalExpertCache<'ctx>> {
        OriginalExpertCache::open(
            self,
            OriginalExpertSlots::sized(slot_bytes, layers, experts)?,
        )
    }
}

impl<'ctx> OriginalExpertCache<'ctx> {
    pub(crate) fn validate_file_source_context(&self, c: &Context<'_>) -> Result<()> {
        self.ensure_live()?;
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }
    pub(crate) fn completed_file_source_member(
        &self,
        c: &Context<'_>,
        layer: usize,
        expert: usize,
        digest: [u8; 32],
    ) -> Result<Option<(ffi::BufferHandle, usize)>> {
        self.validate_file_source_context(c)?;
        if self.file_source_digest != Some(digest) {
            return Err(Error::InvalidSize);
        }
        let Some(slot) = self.owners.iter().position(|p| *p == Some((layer, expert))) else {
            return Ok(None);
        };
        if self.states.get(slot) != Some(&State::Filled) {
            return Ok(None);
        }
        self.slot_handle(slot).map(Some)
    }

    fn open(context: &'ctx Context<'ctx>, table: OriginalExpertSlots) -> Result<Self> {
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let bytes = table.bytes();
        // Literal Original free-VRAM check before the one contiguous cudaMalloc.
        if context.memory_info()?.0 < bytes
            || context
                .allocated_bytes()
                .checked_add(bytes)
                .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::BudgetExceeded);
        }
        let mut states = Vec::new();
        let mut owners = Vec::new();
        states
            .try_reserve_exact(table.slots())
            .map_err(|_| Error::HostAllocation)?;
        owners
            .try_reserve_exact(table.slots())
            .map_err(|_| Error::HostAllocation)?;
        states.resize(table.slots(), State::Empty);
        owners.resize(table.slots(), None);
        let mut cache = Self {
            context,
            buffer: Some(context.allocate(bytes)?),
            table,
            api: None,
            states,
            owners,
            pending: Vec::new(),
            file_source_digest: None,
            fills: 0,
            attempted: false,
            failed: false,
            swap_stream: None,
            fill_stream: None,
            swap_event: None,
            swapping: Vec::new(),
            swap_sources: Vec::new(),
            swap_armed: false,
            swaps: 0,
        };
        let guard = context.enter()?;
        let operation = (|| {
            cache.api = Some(api::AsyncApi::load()?);
            let handle = cache
                .buffer
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .handle
                .ok_or(Error::ContextPoisoned)?;
            handle.validate_extent(bytes)?;
            cache.attempted = true;
            cache
                .api
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .zero(handle.qwen_address(), bytes)?;
            Ok(())
        })();
        let result = combine(operation, guard.finish());
        if let Err(primary) = result {
            if cache.attempted {
                cache.poison();
            }
            return combine(Err(primary), cache.close_inner());
        }
        Ok(cache)
    }
    pub fn slots(&self) -> usize {
        self.table.slots()
    }
    pub fn bytes(&self) -> usize {
        self.table.bytes()
    }
    pub fn resident(&self) -> usize {
        self.table.resident()
    }
    pub fn fills(&self) -> u64 {
        self.fills
    }
    /// Original auto's second memset, device fence, then actual free reading.
    /// Initial open's memset stays queued on the default stream until a real
    /// fill/close/auto fence; no extra success fence is inserted at open.
    pub fn zero_written_free_info(&mut self) -> Result<usize> {
        self.ensure_live()?;
        if self.states.iter().any(|s| *s != State::Empty) || !self.pending.is_empty() {
            return Err(Error::InvalidSize);
        }
        let guard = self.context.enter()?;
        let result = (|| {
            let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            self.attempted = true;
            self.api.as_ref().ok_or(Error::ContextPoisoned)?.zero(
                b.handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
                b.bytes,
            )?;
            self.context.driver.api.synchronize()?;
            self.attempted = false;
            Ok(())
        })();
        let result = combine(result, guard.finish());
        if result.is_err() {
            self.poison();
            return result.map(|_| 0);
        }
        self.context.memory_info().map(|(free, _)| free)
    }
    pub fn set_per_layer_admission(&mut self, enabled: bool) {
        self.table.set_per_layer_admission(enabled);
    }
    pub fn per_layer_admission(&self) -> bool {
        self.table.per_layer_admission()
    }
    pub fn slot_of(&self, layer: usize, expert: usize) -> i32 {
        self.table.slot_of(layer, expert)
    }
    /// The verify window's residency test (`host_res[l * n_expert + e] >= 0`): the slot holding the expert,
    /// only once its bytes were genuinely copied and fenced. A lent, queued or swapped-out slot is a miss.
    pub fn resident_slot(&self, layer: usize, expert: usize) -> Option<usize> {
        let slot = usize::try_from(self.table.slot_of(layer, expert)).ok()?;
        (self.states.get(slot) == Some(&State::Filled)
            && self.owners.get(slot).copied().flatten() == Some((layer, expert)))
        .then_some(slot)
    }
    /// The (layer, expert) a slot was admitted for (or swapped to).
    pub fn slot_owner(&self, slot: usize) -> Option<(usize, usize)> {
        self.owners.get(slot).copied().flatten()
    }
    /// Per-layer slot range `[lo, hi)` of `--expert-cache-per-layer` (R4.2g).
    pub fn layer_slot_range(&self, layer: usize) -> (usize, usize) {
        self.table.layer_slot_range(layer)
    }
    /// Adaptive swaps issued since open.
    pub fn swaps(&self) -> u64 {
        self.swaps
    }
    /// generate.cpp `adapt` (one swap): the slot of `out` (resident, same layer) is given to the expert of
    /// `spans` and its bytes are copied on the adaptive tier's own stream. `out` is a miss from now on and
    /// the new expert becomes resident only when `poll_swaps` sees the batch's event complete.
    pub fn swap_slot_queued(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.ensure_live()?;
        if self.file_source_digest.is_some() || !bank.cache_context_matches(self.context) || !bank.eligible(&spans) {
            return Err(Error::InvalidSize);
        }
        let layer = match spans[0].role() {
            TensorRole::Layer { layer, .. } => usize::from(layer),
            _ => return Err(Error::InvalidSize),
        };
        let to = (layer, spans[0].expert() as usize);
        let from = self.owners.get(slot).copied().flatten().ok_or(Error::InvalidSize)?;
        if !matches!(self.states.get(slot), Some(State::Filled) | Some(State::NeedsRefill)) || self.swap_armed {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        let mut total = 0usize;
        for span in &spans {
            bank.cache_source(span)?;
            total = total.checked_add(span.bytes().len()).ok_or(Error::InvalidSize)?;
        }
        if total > capacity {
            return Err(Error::ShapeMismatch { expected: capacity, actual: total });
        }
        self.swapping.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        self.swap_sources.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        self.table.reassign(slot, from, to)?;
        self.owners[slot] = Some(to);
        // From here the slot holds neither expert until the copy is fenced.
        self.states[slot] = State::NeedsRefill;
        self.swap_sources.push(RetainedFill::Mapped { bank, spans });
        let guard = self.context.enter()?;
        let operation = (|| {
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            if self.swap_stream.is_none() {
                self.swap_stream = Some(api.create_stream()?);
            }
            let stream = self.swap_stream.ok_or(Error::ContextPoisoned)?;
            let RetainedFill::Mapped { bank, spans } = self.swap_sources.last().ok_or(Error::ContextPoisoned)? else {
                return Err(Error::InvalidSize);
            };
            let mut offset = 0usize;
            for span in spans {
                let source = bank.cache_source(span)?;
                for (at, bytes) in bank.copy_pieces(source) {
                    let destination = handle.checked_subspan(capacity, offset + at, bytes)?;
                    api.copy(destination.qwen_address(), &source[at..at + bytes], stream)?;
                }
                offset += source.len();
            }
            Ok(())
        })();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Queued;
        self.swapping.push(slot);
        self.swaps = self.swaps.checked_add(1).ok_or(Error::InvalidSize)?;
        self.fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(())
    }
    /// `cudaEventRecord(adapt_ev, adapt_stream)` after a batch of swaps; nothing to do without swaps.
    pub fn arm_swaps(&mut self) -> Result<()> {
        self.ensure_live()?;
        if self.swapping.is_empty() || self.swap_armed {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let operation = (|| {
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            if self.swap_event.is_none() {
                self.swap_event = Some(api.create_event()?);
            }
            api.record(self.swap_event.ok_or(Error::ContextPoisoned)?, self.swap_stream.ok_or(Error::ContextPoisoned)?)
        })();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.swap_armed = true;
        Ok(())
    }
    /// True while swaps are queued and not yet published (`!pending.empty()`).
    pub fn swaps_pending(&self) -> bool {
        !self.swapping.is_empty()
    }
    /// generate.cpp `apply_pending(false)`: when the batch's event has completed, every swapped slot becomes
    /// resident (`host_res[in] = slot`) and its sources are released. NOT_READY publishes nothing.
    pub fn poll_swaps(&mut self) -> Result<bool> {
        self.ensure_live()?;
        if self.swapping.is_empty() {
            return Ok(true);
        }
        if !self.swap_armed {
            return Ok(false);
        }
        let guard = self.context.enter()?;
        let query = self
            .api
            .as_ref()
            .ok_or(Error::ContextPoisoned)
            .and_then(|api| api.query(self.swap_event.ok_or(Error::ContextPoisoned)?));
        match combine(query, guard.finish()) {
            Err(error) => {
                self.poison();
                Err(error)
            }
            Ok(false) => Ok(false),
            Ok(true) => {
                self.complete_swaps();
                Ok(true)
            }
        }
    }
    fn complete_swaps(&mut self) {
        for &slot in &self.swapping {
            if self.states[slot] == State::Queued {
                self.states[slot] = State::Filled;
            }
        }
        self.swapping.clear();
        self.swap_sources.clear();
        self.swap_armed = false;
    }
    /// generate.cpp `apply_pending(true)`: wait for the swaps in flight, then publish them.
    pub fn wait_swaps(&mut self) -> Result<()> {
        self.ensure_live()?;
        if self.swapping.is_empty() {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let wait = self
            .api
            .as_ref()
            .ok_or(Error::ContextPoisoned)
            .and_then(|api| api.synchronize_stream(self.swap_stream.ok_or(Error::ContextPoisoned)?));
        let result = combine(wait, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.complete_swaps();
        Ok(())
    }
    /// Model-free probes only (feature `expert-tier-probe`): fill an admitted slot from caller bytes with a
    /// blocking copy. Production fills come from the registered model bank or the pinned file source only.
    #[cfg(any(test, feature = "expert-tier-probe"))]
    pub fn probe_fill_slot(&mut self, slot: usize, bytes: &[u8]) -> Result<()> {
        self.ensure_live()?;
        if self.owners.get(slot).copied().flatten().is_none() || !self.pending.is_empty() || !self.swapping.is_empty() {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        if bytes.is_empty() || bytes.len() > capacity {
            return Err(Error::InvalidSize);
        }
        let handle = handle.checked_subspan(capacity, 0, bytes.len())?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_from(handle, bytes);
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Filled;
        self.fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(())
    }
    pub fn admit(&mut self, layer: usize, expert: usize) -> Result<i32> {
        self.ensure_live()?;
        let slot = self.table.admit(layer, expert);
        if slot >= 0 {
            self.owners[slot as usize] = Some((layer, expert));
        }
        Ok(slot)
    }
    fn ensure_live(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() || self.buffer.is_none() {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    fn slot_handle(&self, slot: usize) -> Result<(ffi::BufferHandle, usize)> {
        self.ensure_live()?;
        let (offset, bytes) = self.table.slot_span(slot)?;
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((
            b.handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(b.bytes, offset, bytes)?,
            bytes,
        ))
    }
    /// Same encoded gate/up/down layout as Original native_expert::Format.
    /// Three immutable registered role slices replace the contiguous host blob;
    /// destination bytes and ordering are identical, with no assembled clone.
    pub fn fill_slot_queued(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued_on(slot, bank, spans, false)
    }
    /// `fill_slot_queued` on the cache's own non-blocking stream: other users of the default stream (small synchronous
    /// uploads of the decode phase) do not wait behind the copies. `sync_queued` is still the fence.
    pub fn fill_slot_queued_async(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued_on(slot, bank, spans, true)
    }
    fn fill_slot_queued_on(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
        own_stream: bool,
    ) -> Result<()> {
        self.ensure_live()?;
        if self.file_source_digest.is_some() {
            return Err(Error::InvalidSize);
        }
        if !bank.cache_context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !bank.eligible(&spans) {
            return Err(Error::InvalidSize);
        }
        let layer = match spans[0].role() {
            TensorRole::Layer { layer, .. } => usize::from(layer),
            _ => return Err(Error::InvalidSize),
        };
        if self.owners.get(slot).copied().flatten() != Some((layer, spans[0].expert() as usize)) {
            return Err(Error::InvalidSize);
        }
        if self.states.get(slot) == Some(&State::Queued) {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        let mut total = 0usize;
        for span in &spans {
            bank.cache_source(span)?;
            total = total
                .checked_add(span.bytes().len())
                .ok_or(Error::InvalidSize)?;
        }
        if total > capacity {
            return Err(Error::ShapeMismatch {
                expected: capacity,
                actual: total,
            });
        }
        self.pending
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let next_fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        // Retain the real Arc/Rc-backed registered source BEFORE any enqueue.
        self.pending.push(RetainedFill::Mapped { bank, spans });
        let guard = self.context.enter()?;
        let operation = (|| {
            let RetainedFill::Mapped { bank, spans } =
                self.pending.last().ok_or(Error::ContextPoisoned)?
            else {
                return Err(Error::InvalidSize);
            };
            let stream = if own_stream {
                if self.fill_stream.is_none() {
                    self.fill_stream = Some(self.api.as_ref().ok_or(Error::ContextPoisoned)?.create_stream()?);
                }
                self.fill_stream.ok_or(Error::ContextPoisoned)?
            } else {
                api::Stream(0)
            };
            let mut offset = 0usize;
            for span in spans {
                let source = bank.cache_source(span)?;
                for (at, bytes) in bank.copy_pieces(source) {
                    let destination = handle.checked_subspan(capacity, offset + at, bytes)?;
                    self.attempted = true;
                    self.api.as_ref().ok_or(Error::ContextPoisoned)?.copy(
                        destination.qwen_address(),
                        &source[at..at + bytes],
                        stream,
                    )?;
                }
                offset += source.len();
            }
            Ok(())
        })();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Queued;
        self.fills = next_fills;
        Ok(())
    }
    /// Original contiguous G/U/D startup/refill: one actual H2D on the default
    /// stream. The authentic assembled source and its admitted FD/context stay
    /// owned by this cache until the batch fence. A table admission is not a hit.
    pub fn fill_file_slot_queued(
        &mut self,
        slot: usize,
        blob: crate::OriginalFileExpertBlob<'ctx>,
    ) -> Result<()> {
        self.ensure_live()?;
        blob.validate_context(self.context)?;
        let digest = blob.source_digest();
        if self.file_source_digest.is_some_and(|bound| bound != digest)
            || self.file_source_digest.is_none() && self.states.iter().any(|s| *s != State::Empty)
            || self
                .pending
                .iter()
                .any(|fill| matches!(fill, RetainedFill::Mapped { .. }))
        {
            return Err(Error::InvalidSize);
        }
        if self.owners.get(slot).copied().flatten()
            != Some((usize::from(blob.layer()), blob.expert() as usize))
            || self.states.get(slot) == Some(&State::Queued)
        {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        if blob.bytes().len() > capacity {
            return Err(Error::ShapeMismatch {
                expected: capacity,
                actual: blob.bytes().len(),
            });
        }
        self.pending
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let next_fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        self.pending.push(RetainedFill::File(blob));
        self.file_source_digest = Some(digest);
        let guard = self.context.enter()?;
        let copy = (|| {
            let RetainedFill::File(blob) = self.pending.last().ok_or(Error::ContextPoisoned)?
            else {
                return Err(Error::InvalidSize);
            };
            blob.validate_context(self.context)?;
            self.attempted = true;
            self.api.as_ref().ok_or(Error::ContextPoisoned)?.copy(
                handle.qwen_address(),
                blob.bytes(),
                api::Stream(0),
            )
        })();
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Queued;
        self.fills = next_fills;
        Ok(())
    }
    /// Actual retained host charge for pending owned file assemblies, so the
    /// caller subtracts it before assembling the next expert in a startup batch.
    pub fn pending_file_host_bytes(&self) -> Result<usize> {
        self.ensure_live()?;
        let metadata = self
            .pending
            .capacity()
            .checked_mul(std::mem::size_of::<RetainedFill<'ctx>>())
            .ok_or(Error::BudgetExceeded)?;
        self.pending
            .iter()
            .try_fold(metadata, |n, fill| match fill {
                RetainedFill::File(blob) => n
                    .checked_add(blob.bytes().len())
                    .and_then(|n| n.checked_add(blob.retained_metadata_bytes()))
                    .ok_or(Error::BudgetExceeded),
                RetainedFill::Mapped { .. } => Ok(n),
            })
    }
    /// Startup uses Original's blocking cudaMemcpy semantics, rather than
    /// substituting a queued batch. The same owned blob survives uncertain DMA.
    pub fn fill_file_slot_blocking(
        &mut self,
        slot: usize,
        blob: crate::OriginalFileExpertBlob<'ctx>,
    ) -> Result<()> {
        self.ensure_live()?;
        blob.validate_context(self.context)?;
        if !self.pending.is_empty() {
            return Err(Error::InvalidSize);
        }
        let digest = blob.source_digest();
        if self.file_source_digest.is_some_and(|bound| bound != digest)
            || self.file_source_digest.is_none() && self.states.iter().any(|s| *s != State::Empty)
            || self.owners.get(slot).copied().flatten()
                != Some((usize::from(blob.layer()), blob.expert() as usize))
        {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        let count = blob.bytes().len();
        let handle = handle.checked_subspan(capacity, 0, count)?;
        self.pending
            .try_reserve(1)
            .map_err(|_| Error::HostAllocation)?;
        let next_fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        self.pending.push(RetainedFill::File(blob));
        self.file_source_digest = Some(digest);
        let guard = self.context.enter()?;
        self.attempted = true;
        let copy = (|| {
            let RetainedFill::File(blob) = self.pending.last().ok_or(Error::ContextPoisoned)?
            else {
                return Err(Error::InvalidSize);
            };
            blob.validate_context(self.context)?;
            self.context.driver.api.copy_from(handle, blob.bytes())
        })();
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Filled;
        self.fills = next_fills;
        self.attempted = false;
        self.pending.clear();
        Ok(())
    }
    pub fn verify_file_slot(
        &mut self,
        slot: usize,
        blob: &crate::OriginalFileExpertBlob<'ctx>,
    ) -> Result<()> {
        self.sync_queued()?;
        blob.validate_context(self.context)?;
        if self.file_source_digest != Some(blob.source_digest())
            || self.owners.get(slot).copied().flatten()
                != Some((usize::from(blob.layer()), blob.expert() as usize))
            || self.states.get(slot) != Some(&State::Filled)
        {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        let count = blob.bytes().len();
        let handle = handle.checked_subspan(capacity, 0, count)?;
        let mut got = Vec::new();
        got.try_reserve_exact(count)
            .map_err(|_| Error::HostAllocation)?;
        got.resize(count, 0);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut got);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.poison();
            std::mem::forget(got);
            return combine(combine(copy, sync), guard.finish());
        }
        combine(combine(copy, sync), guard.finish())?;
        if got.as_slice() != blob.bytes() {
            self.states[slot] = State::NeedsRefill;
            return Err(Error::InvalidDriverValue(
                "Original expert cache source byte mismatch",
            ));
        }
        Ok(())
    }
    /// Exactly one default-stream fence for all preceding startup/refill copies.
    /// NOT_READY/transport errors never publish the table as usable GPU weights.
    pub fn sync_queued(&mut self) -> Result<()> {
        self.wait_swaps()?;
        self.ensure_live()?;
        if !self.attempted {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let wait = self
            .api
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .synchronize_stream(api::Stream(0));
        let wait = match (wait, self.fill_stream, self.api.as_ref()) {
            (Ok(()), Some(stream), Some(api)) => api.synchronize_stream(stream),
            (wait, _, _) => wait,
        };
        let result = combine(wait, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        for state in &mut self.states {
            if *state == State::Queued {
                *state = State::Filled;
            }
        }
        self.attempted = false;
        self.pending.clear();
        Ok(())
    }
    pub fn fill_slot_blocking(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued(slot, bank, spans)?;
        self.sync_queued()
    }
    /// Actual startup byte audit against the same retained source. Neither
    /// finite values nor successful allocation substitutes for this readback.
    pub fn verify_slot(
        &mut self,
        slot: usize,
        bank: &MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.sync_queued()?;
        if !bank.cache_context_matches(self.context) || !bank.eligible(spans) {
            return Err(Error::ContextMismatch);
        }
        let layer = match spans[0].role() {
            TensorRole::Layer { layer, .. } => usize::from(layer),
            _ => return Err(Error::InvalidSize),
        };
        if self.owners.get(slot).copied().flatten() != Some((layer, spans[0].expert() as usize))
            || self.states.get(slot) != Some(&State::Filled)
        {
            return Err(Error::InvalidSize);
        }
        let count = spans.iter().try_fold(0usize, |n, s| {
            n.checked_add(s.bytes().len()).ok_or(Error::InvalidSize)
        })?;
        let (handle, capacity) = self.slot_handle(slot)?;
        let handle = handle.checked_subspan(capacity, 0, count)?;
        let mut got = Vec::new();
        got.try_reserve_exact(count)
            .map_err(|_| Error::HostAllocation)?;
        got.resize(count, 0);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut got);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.poison();
            std::mem::forget(got);
            return combine(combine(copy, sync), guard.finish());
        }
        combine(combine(copy, sync), guard.finish())?;
        let mut offset = 0;
        for span in spans {
            let source = bank.cache_source(span)?;
            if got[offset..offset + source.len()] != *source {
                self.states[slot] = State::NeedsRefill;
                return Err(Error::InvalidDriverValue(
                    "Original expert cache source byte mismatch",
                ));
            }
            offset += source.len();
        }
        Ok(())
    }
    /// Private consumers receive checked nonowning handles only after genuine
    /// completion. No synthetic DeviceBuffer is minted for a slot subspan.
    pub(crate) fn completed_slot(&self, slot: usize) -> Result<(ffi::BufferHandle, usize)> {
        if self.states.get(slot) != Some(&State::Filled) {
            return Err(Error::InvalidSize);
        }
        self.slot_handle(slot)
    }
    pub fn choose_loan(
        &self,
        requested: usize,
        auto: bool,
        auto_max: usize,
        context: usize,
        lend_percent: usize,
        needed: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        self.ensure_live()?;
        self.table
            .choose_loan(requested, auto, auto_max, context, lend_percent, needed)
    }
    /// generate.cpp `part_slots`: the slots from the end of the cache that hold `bytes_needed`.
    pub fn lend_slots(&self, bytes_needed: usize) -> Result<usize> {
        self.ensure_live()?;
        self.table.lend_slots(bytes_needed)
    }
    /// Holding this owner excludes every cache refill/use through &mut self.
    /// Overwritten residents remain NeedsRefill after the loan ends until their
    /// real original bytes have been copied and fenced again.
    pub fn lend_prefill_tail<'loan>(
        &'loan mut self,
        slots: usize,
        options: PrefillLayoutOptions,
    ) -> Result<OriginalPrefillArena<'loan, 'ctx>> {
        if crate::arch_ptx::chunk_drain() {
            self.context.synchronize()?;
        }
        self.sync_queued()?;
        let (offset, bytes) = self.table.loan_span(slots)?;
        if options.carve()?.source_bytes_needed > bytes {
            return Err(Error::BudgetExceeded);
        }
        let first = self.table.slots() - slots;
        for state in &mut self.states[first..] {
            if *state == State::Filled {
                *state = State::NeedsRefill;
            }
        }
        let prefix = OriginalCachePrefix {
            table: &self.table,
            states: &self.states[..first],
        };
        OriginalPrefillArena::from_cache_tail(
            self.buffer.as_mut().ok_or(Error::ContextPoisoned)?,
            offset,
            bytes,
            options,
            prefix,
        )
    }
    pub fn needs_refill(&self, slot: usize) -> Result<Option<(usize, usize)>> {
        self.ensure_live()?;
        let state = self.states.get(slot).ok_or(Error::InvalidSize)?;
        Ok(if *state == State::NeedsRefill {
            self.owners[slot]
        } else {
            None
        })
    }
    fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.buffer.is_none() {
            return Ok(());
        }
        let drain = self.sync_queued();
        if drain.is_err() || self.context.is_poisoned() {
            self.poison();
            std::mem::forget(std::mem::take(&mut self.pending));
            std::mem::forget(std::mem::take(&mut self.swap_sources));
            if let Some(buffer) = self.buffer.take() {
                std::mem::forget(buffer);
            }
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
            return drain.and(Err(Error::ContextPoisoned));
        }
        self.failed = true;
        self.pending.clear();
        let mut released = Ok(());
        if self.swap_event.is_some() || self.swap_stream.is_some() || self.fill_stream.is_some() {
            let guard = self.context.enter()?;
            if let Some(api) = self.api.as_ref() {
                if let Some(event) = self.swap_event.take() {
                    released = combine(released, api.destroy_event(event));
                }
                if let Some(stream) = self.fill_stream.take() {
                    released = combine(released, api.destroy_stream(stream));
                }
                if let Some(stream) = self.swap_stream.take() {
                    released = combine(released, api.destroy_stream(stream));
                }
            }
            released = combine(released, guard.finish());
        }
        let released = combine(released, self.buffer.take().ok_or(Error::ContextPoisoned)?.release());
        self.api.take();
        released
    }
}
impl Drop for OriginalExpertCache<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
