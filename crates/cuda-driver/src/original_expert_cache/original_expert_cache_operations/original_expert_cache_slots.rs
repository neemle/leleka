//! Expert cache opening and slot bookkeeping: the free-VRAM and budget check before the single arena allocation,
//! zeroing, slot/owner/layer-range queries and counters, and the planning and copy of queued slot swaps.

use super::{
    Context, Error, MappedExpertBank, OriginalExpertCache, OriginalExpertSlots, Rc, ResidentExpertBankSpan, Result,
    RetainedFill, State, TensorRole, api, combine, ffi,
};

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

    pub(in super::super) fn open(context: &'ctx Context<'ctx>, table: OriginalExpertSlots) -> Result<Self> {
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let bytes = table.bytes();
        // Literal Original free-VRAM check before the one contiguous cudaMalloc.
        if context.memory_info()?.0 < bytes
            || context.allocated_bytes().checked_add(bytes).is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::BudgetExceeded);
        }
        let mut cache = Self::unopened(context, table, bytes)?;
        let guard = context.enter()?;
        let operation = cache.load_and_zero(bytes);
        let result = combine(operation, guard.finish());
        if let Err(primary) = result {
            if cache.attempted {
                cache.poison();
            }
            return combine(Err(primary), cache.close_inner());
        }
        Ok(cache)
    }
    fn unopened(context: &'ctx Context<'ctx>, table: OriginalExpertSlots, bytes: usize) -> Result<Self> {
        let mut states = Vec::new();
        let mut owners = Vec::new();
        states.try_reserve_exact(table.slots()).map_err(|_| Error::HostAllocation)?;
        owners.try_reserve_exact(table.slots()).map_err(|_| Error::HostAllocation)?;
        states.resize(table.slots(), State::Empty);
        owners.resize(table.slots(), None);
        Ok(Self {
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
            fill_event: None,
            batch_refused: false,
            swap_event: None,
            swapping: Vec::new(),
            swap_sources: Vec::new(),
            swap_armed: false,
            swaps: 0,
        })
    }
    fn load_and_zero(&mut self, bytes: usize) -> Result<()> {
        self.api = Some(api::AsyncApi::load()?);
        let handle = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_extent(bytes)?;
        self.attempted = true;
        self.api.as_ref().ok_or(Error::ContextPoisoned)?.zero(handle.qwen_address(), bytes)?;
        Ok(())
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
        let result = self.zero_arena();
        let result = combine(result, guard.finish());
        if result.is_err() {
            self.poison();
            return result.map(|_| 0);
        }
        self.context.memory_info().map(|(free, _)| free)
    }
    fn zero_arena(&mut self) -> Result<()> {
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        self.attempted = true;
        self.api
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .zero(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address(), b.bytes)?;
        self.context.driver.api.synchronize()?;
        self.attempted = false;
        Ok(())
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
    /// Every routed expert of every layer has its own slot (whatever the slot's fill state now): a decode window over
    /// this cache can record without the PCIe and CPU legs (`WindowPolicy::resident_only`).
    pub fn admits_every_expert(&self) -> bool {
        self.table.admits_every_expert()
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
        let plan = self.plan_swap(slot, &bank, &spans)?;
        self.swapping.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        self.swap_sources.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        self.table.reassign(slot, plan.from, plan.to)?;
        self.owners[slot] = Some(plan.to);
        // From here the slot holds neither expert until the copy is fenced.
        self.states[slot] = State::NeedsRefill;
        self.swap_sources.push(RetainedFill::Mapped { bank, spans: Box::new(spans) });
        let guard = self.context.enter()?;
        let operation = self.copy_swap_sources(plan.handle, plan.capacity);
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
    fn plan_swap(
        &self,
        slot: usize,
        bank: &Rc<MappedExpertBank<'ctx>>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<SwapPlan> {
        self.ensure_live()?;
        if self.file_source_digest.is_some() || !bank.cache_context_matches(self.context) || !bank.eligible(spans) {
            return Err(Error::InvalidSize);
        }
        let to = (span_layer(spans)?, spans[0].expert() as usize);
        let from = self.owners.get(slot).copied().flatten().ok_or(Error::InvalidSize)?;
        if self.swap_blocked(slot) {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        check_total(bank, spans, capacity)?;
        Ok(SwapPlan { to, from, handle, capacity })
    }
    /// A slot can be swapped only while filled (or awaiting refill) and no batch is already armed.
    fn swap_blocked(&self, slot: usize) -> bool {
        !matches!(self.states.get(slot), Some(State::Filled) | Some(State::NeedsRefill)) || self.swap_armed
    }
    fn copy_swap_sources(&mut self, handle: ffi::BufferHandle, capacity: usize) -> Result<()> {
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        if self.swap_stream.is_none() {
            self.swap_stream = Some(api.create_stream()?);
        }
        let stream = self.swap_stream.ok_or(Error::ContextPoisoned)?;
        let RetainedFill::Mapped { bank, spans } = self.swap_sources.last().ok_or(Error::ContextPoisoned)? else {
            return Err(Error::InvalidSize);
        };
        queue_span_copies(api, bank, spans, SlotRegion { handle, capacity }, stream)
    }
}
/// Where a swap moves a slot: the expert it holds now, the expert it receives, and the slot's bytes.
struct SwapPlan {
    to: (usize, usize),
    from: (usize, usize),
    handle: ffi::BufferHandle,
    capacity: usize,
}
/// The device bytes of one expert slot: its buffer handle and the capacity the three spans must fit.
#[derive(Clone, Copy)]
struct SlotRegion {
    handle: ffi::BufferHandle,
    capacity: usize,
}
/// The layer all three spans of one expert belong to.
pub(super) fn span_layer(spans: &[ResidentExpertBankSpan; 3]) -> Result<usize> {
    match spans[0].role() {
        TensorRole::Layer { layer, .. } => Ok(usize::from(layer)),
        _ => Err(Error::InvalidSize),
    }
}
/// The three spans must be registered sources and fit the slot (`capacity` bytes) together.
pub(super) fn check_total(
    bank: &MappedExpertBank<'_>,
    spans: &[ResidentExpertBankSpan; 3],
    capacity: usize,
) -> Result<()> {
    let mut total = 0usize;
    for span in spans {
        bank.cache_source(span)?;
        total = total.checked_add(span.bytes().len()).ok_or(Error::InvalidSize)?;
    }
    if total > capacity {
        return Err(Error::ShapeMismatch { expected: capacity, actual: total });
    }
    Ok(())
}
/// Queues the copies of every span back to back into the slot on `stream`.
fn queue_span_copies(
    api: &api::AsyncApi,
    bank: &MappedExpertBank<'_>,
    spans: &[ResidentExpertBankSpan; 3],
    slot: SlotRegion,
    stream: api::Stream,
) -> Result<()> {
    let SlotRegion { handle, capacity } = slot;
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
}
