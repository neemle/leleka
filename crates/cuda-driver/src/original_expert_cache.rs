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

mod impl_originalcacheprefix;
mod impl_originalexpertcache;
mod impl_drop_for_originalexpertcache;
