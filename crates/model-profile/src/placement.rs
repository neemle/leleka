//! Where the routed experts live: the profile's placement values and the pure allocation that decides, from the
//! measured free VRAM, how many routed experts stay on the card.
//!
//! The order of the card is: (1) the KV session of the configured context and the working buffers, always reserved;
//! (2) the dense weights (attention, GDN, router, shared experts, head); (3) the routed experts, as many as the rest
//! holds, taken round-robin over the layers so every layer keeps an equal share (a heat estimate would only reorder
//! them); (4) what is left stays in the mapped file and is staged on demand. Everything fitting is the case where
//! step (3) places all of them; a partial set is a normal outcome, not a fallback.
//!
//! Nothing here reads a device or an environment. The caller measures (free VRAM, the slot bytes of every layer's
//! experts, what the stack has already placed) and this module returns the allocation and the numbers behind it, so
//! the serving path, its start-up log and the later autotune start from one function.

use serde::Deserialize;
use std::fmt;

/// What the profile wants for the routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpertResidency {
    /// As many experts as the free VRAM holds after the KV session, the dense weights and the working buffers.
    Auto,
    /// As `Auto` but a set that is not complete is refused at start (for hosts that must not stage).
    All,
    /// Never the computed set: the hot subset of the operator's profile and staging (the Flash-Next-era behaviour).
    Subset,
}

/// The precision of the KV the session holds. Only 8 bit is planned for: it is enough, and the wider forms are not
/// sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvQuant {
    Int8,
}

/// The placement values of one model: a profile section with a compiled default (`KernelSet::placement`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub expert_residency: ExpertResidency,
    /// VRAM kept free beyond every counted item (allocator slack, fragmentation, the driver's own use).
    pub safety_margin_mib: u32,
    /// The pace at which the resident set is read from the mapped model file at load, so the disk is never read at
    /// its peak.
    pub warm_rate_mib_s: u32,
    pub kv_quant: KvQuant,
    /// The context the KV session is reserved for.
    pub context_tokens: u32,
}

impl Placement {
    pub const MAX_MARGIN_MIB: u32 = 8192;
    pub const MAX_WARM_RATE_MIB_S: u32 = 65_536;
    /// The smallest launch context a profile may name (the serving geometry admits any whole page count below the
    /// trained 262,144; the allocation reads the launch context, this bound only keeps a profile's default sane).
    pub const MIN_CONTEXT_TOKENS: u32 = 16_384;
    pub const MAX_CONTEXT_TOKENS: u32 = 1 << 24;

    pub const fn in_bounds(&self) -> bool {
        self.safety_margin_mib <= Self::MAX_MARGIN_MIB
            && self.warm_rate_mib_s >= 1
            && self.warm_rate_mib_s <= Self::MAX_WARM_RATE_MIB_S
            && self.context_tokens >= Self::MIN_CONTEXT_TOKENS
            && self.context_tokens <= Self::MAX_CONTEXT_TOKENS
    }
}

/// What the KV session of the served model costs at a context: the int8 cells (codes and scales) per token, split into
/// the part held in VRAM (the resident window, the page tables and the prompt staging pool) and the part held in the
/// pinned host copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSpec {
    /// VRAM that does not depend on the context (the resident window of every full-attention layer).
    pub vram_fixed_bytes: u64,
    /// VRAM per token of the context (the prompt staging pool and the page tables).
    pub vram_bytes_per_token: u64,
    /// Pinned host bytes per token of the context (every full-attention layer's cells).
    pub host_bytes_per_token: u64,
    /// The most tokens the serving geometry admits.
    pub max_tokens: u64,
}

const MIB: u64 = 1 << 20;

impl KvSpec {
    pub fn vram_bytes(&self, tokens: u64) -> u64 {
        self.vram_fixed_bytes.saturating_add(self.vram_bytes_per_token.saturating_mul(tokens))
    }
    pub fn host_bytes(&self, tokens: u64) -> u64 {
        self.host_bytes_per_token.saturating_mul(tokens)
    }
    /// The largest context whose VRAM part fits `vram_bytes`, never past the serving geometry (`0`: none fits).
    pub fn largest_context(&self, vram_bytes: u64) -> u64 {
        let tokens = vram_bytes.saturating_sub(self.vram_fixed_bytes) / self.vram_bytes_per_token.max(1);
        if vram_bytes < self.vram_fixed_bytes { 0 } else { tokens.min(self.max_tokens) }
    }
}

/// The requested context cannot be served: its KV and the working buffers alone do not fit, or it is past the serving
/// geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextTooLarge {
    pub requested_tokens: u64,
    pub largest_tokens: u64,
}

impl fmt::Display for ContextTooLarge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a context of {} tokens cannot be served: its KV and the working buffers do not fit this card's free VRAM, \
             or it is past the serving geometry; the largest context that fits is {} tokens",
            self.requested_tokens, self.largest_tokens
        )
    }
}

/// What the stack measured when it sizes the expert cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget<'a> {
    /// Free VRAM now, under the context budget, MiB: the KV session, the dense weights, the draft pack and the arenas
    /// are already placed.
    pub free_mib: u64,
    /// The VRAM of the KV session already placed, MiB (at the serving geometry).
    pub kv_placed_mib: u64,
    pub kv: KvSpec,
    /// The context the user asked for at launch (the profile's default is `Placement::context_tokens`).
    pub context_tokens: u64,
    /// Everything else already placed, MiB (dense weights, head, draft pack, arenas), measured by the allocator.
    pub weights_and_buffers_mib: u64,
    /// The bytes of one expert's slot of each layer (aligned), in layer order.
    pub layer_slot_bytes: &'a [u64],
    pub experts_per_layer: usize,
    /// The empty slots the prompt path borrows as its working buffers, bytes.
    pub prompt_tail_bytes: u64,
    /// The window's PCIe staging blobs, bytes.
    pub staging_bytes: u64,
    /// The operator's VRAM reserves (`reserve_mib` and `decode_reserve_mib`), MiB: they also hold the per-request
    /// verifier assembly (window graphs, bank, canonical state).
    pub reserve_mib: u64,
    pub safety_margin_mib: u64,
}

/// The allocation of the routed experts and the numbers it came from (MiB unless named).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub experts_resident: usize,
    pub experts_total: usize,
    pub experts_mib: u64,
    pub experts_total_mib: u64,
    /// The working reserve kept free: prompt tail, staging, reserves and margin.
    pub working_mib: u64,
    pub free_mib: u64,
    /// The context the KV is reserved for, and what it costs in VRAM and in pinned host memory.
    pub context_tokens: u64,
    pub kv_mib: u64,
    pub kv_host_mib: u64,
    pub weights_and_buffers_mib: u64,
    /// Free VRAM left once the resident experts and the working reserve are placed.
    pub left_mib: u64,
}

impl Allocation {
    pub fn is_complete(&self) -> bool {
        self.experts_resident == self.experts_total
    }
    /// The start-up budget line.
    pub fn report(&self, note: &str) -> String {
        format!(
            "expert placement: KV {} MiB in VRAM (+{} MiB pinned host) for {} tokens, int8; weights and buffers {} \
             MiB placed; working reserve {} MiB; experts resident {}/{} ({} of {} MiB); free {} MiB, {} MiB left; \
             {note}",
            self.kv_mib,
            self.kv_host_mib,
            self.context_tokens,
            self.weights_and_buffers_mib,
            self.working_mib,
            self.experts_resident,
            self.experts_total,
            self.experts_mib,
            self.experts_total_mib,
            self.free_mib,
            self.left_mib
        )
    }
}

impl fmt::Display for Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.report(if self.is_complete() { "every expert resident" } else { "the rest is staged" }))
    }
}

impl Budget<'_> {
    /// What the working buffers keep free: the prompt tail, the staging blobs, the operator's reserves and the margin.
    fn working_bytes(&self) -> u64 {
        let reserves = self.reserve_mib.saturating_add(self.safety_margin_mib).saturating_mul(MIB);
        self.prompt_tail_bytes.saturating_add(self.staging_bytes).saturating_add(reserves)
    }
}

/// `(experts, bytes)` of the routed experts that fit `room`, one expert of every layer in turn (expert 0 of all
/// layers, then expert 1, ...) so every layer keeps an equal share.
fn share_experts(layer_slot_bytes: &[u64], experts_per_layer: usize, room: u64) -> (usize, u64) {
    let round: u64 = layer_slot_bytes.iter().fold(0u64, |sum, &bytes| sum.saturating_add(bytes));
    let rounds = if round == 0 { 0 } else { (room / round).min(experts_per_layer as u64) };
    let (mut resident, mut used) = (rounds as usize * layer_slot_bytes.len(), rounds * round);
    if rounds < experts_per_layer as u64 {
        for &bytes in layer_slot_bytes {
            if used.saturating_add(bytes) > room {
                break;
            }
            (used, resident) = (used + bytes, resident + 1);
        }
    }
    (resident, used)
}

/// The KV of the requested context and the working buffers come first; the routed experts take what is left. A context
/// whose KV and working buffers alone do not fit is refused with the largest one that does.
pub fn allocate(budget: &Budget<'_>) -> Result<Allocation, ContextTooLarge> {
    let working_bytes = budget.working_bytes();
    // the placed KV session is part of what the experts and the KV share; it cannot shrink below what it holds
    let available = budget.free_mib.saturating_add(budget.kv_placed_mib).saturating_mul(MIB);
    let kv_bytes = budget.kv.vram_bytes(budget.context_tokens).max(budget.kv_placed_mib.saturating_mul(MIB));
    let for_kv = available.saturating_sub(working_bytes);
    if budget.context_tokens > budget.kv.max_tokens || kv_bytes > for_kv {
        let largest_tokens = budget.kv.largest_context(for_kv);
        return Err(ContextTooLarge { requested_tokens: budget.context_tokens, largest_tokens });
    }
    let room = for_kv - kv_bytes;
    let (resident, used) = share_experts(budget.layer_slot_bytes, budget.experts_per_layer, room);
    let everything: u64 = budget.layer_slot_bytes.iter().fold(0u64, |sum, &bytes| sum.saturating_add(bytes));
    Ok(Allocation {
        experts_resident: resident,
        experts_total: budget.layer_slot_bytes.len().saturating_mul(budget.experts_per_layer),
        experts_mib: used.div_ceil(MIB),
        experts_total_mib: everything.saturating_mul(budget.experts_per_layer as u64).div_ceil(MIB),
        working_mib: working_bytes.div_ceil(MIB),
        free_mib: budget.free_mib,
        context_tokens: budget.context_tokens,
        kv_mib: kv_bytes.div_ceil(MIB),
        kv_host_mib: budget.kv.host_bytes(budget.context_tokens).div_ceil(MIB),
        weights_and_buffers_mib: budget.weights_and_buffers_mib,
        left_mib: (room - used).div_ceil(MIB),
    })
}


/// What the stack knows before it places anything: the free VRAM, the whole KV session of the launch context on the
/// card, and what the model cannot stage (its weights outside the routed experts, the working reserve).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvWindowInputs {
    pub free_bytes: u64,
    /// The KV session with every page of the context resident on the card (and its prompt staging pool).
    pub whole_kv_bytes: u64,
    /// The model's files, and the routed experts among them: the rest is on the card whatever the placement.
    pub model_bytes: u64,
    pub routed_bytes: u64,
    /// The prompt tail, the staging blobs, the reserves and the margin.
    pub working_bytes: u64,
}

impl KvWindowInputs {
    /// What may not be staged: the weights outside the routed experts and the working reserve.
    pub fn mandatory_bytes(&self) -> u64 {
        self.model_bytes.saturating_sub(self.routed_bytes).saturating_add(self.working_bytes)
    }
    /// The KV is placed first: the whole session stays on the card when it fits next to what may not be staged, before
    /// any routed expert; otherwise the streamed window with the pinned host image of the context.
    pub fn whole_kv_fits(&self) -> bool {
        self.whole_kv_bytes.saturating_add(self.mandatory_bytes()) <= self.free_bytes
    }
    /// Before the KV session takes any memory: the streamed window's KV of the launch context (`window`) must fit next
    /// to what may not be staged, else the context is refused with the largest one that does. `allocate` checks again
    /// once the session and the weights are placed; this one counts less (only the model files and the working
    /// reserve), so it never refuses a context `allocate` would admit.
    pub fn check_context(&self, window: &KvSpec, context_tokens: u64) -> Result<(), ContextTooLarge> {
        let for_kv = self.free_bytes.saturating_sub(self.mandatory_bytes());
        if context_tokens > window.max_tokens || window.vram_bytes(context_tokens) > for_kv {
            let largest_tokens = window.largest_context(for_kv);
            return Err(ContextTooLarge { requested_tokens: context_tokens, largest_tokens });
        }
        Ok(())
    }
}

/// The residency the stack applies: the profile's mode (or the operator's test override) against the allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// The computed set of this many experts stays in VRAM (all of them, or a partial set); the rest is staged.
    Computed(usize),
    /// The operator's profile or slots decide, as before.
    Operator,
    /// `ExpertResidency::All` asked for every expert and they do not fit.
    Refused,
}

pub fn decide(mode: ExpertResidency, allocation: &Allocation) -> Residency {
    match mode {
        ExpertResidency::Subset => Residency::Operator,
        ExpertResidency::All if !allocation.is_complete() => Residency::Refused,
        _ if allocation.experts_resident == 0 => Residency::Operator,
        _ => Residency::Computed(allocation.experts_resident),
    }
}

/// The experts of a computed set in the order they are placed: all of them layer by layer when the set is complete
/// (the order of the file), else one expert of every layer in turn so each layer keeps the same share.
pub fn placement_order(layers: usize, experts_per_layer: usize, resident: usize) -> Vec<(u16, u16)> {
    let resident = resident.min(layers.saturating_mul(experts_per_layer));
    let mut pairs = Vec::with_capacity(resident);
    if resident == layers * experts_per_layer {
        pairs.extend((0..layers).flat_map(|layer| (0..experts_per_layer).map(move |e| (layer as u16, e as u16))));
    } else {
        pairs.extend((0..experts_per_layer).flat_map(|e| (0..layers).map(move |layer| (layer as u16, e as u16))));
        pairs.truncate(resident);
    }
    pairs
}


#[cfg(test)]
mod tests;
