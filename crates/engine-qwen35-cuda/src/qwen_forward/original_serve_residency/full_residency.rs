//! The computed default for where the routed experts live: the KV of the requested context and the working buffers
//! come first, then as many routed experts as the free VRAM holds (all of them when everything fits, a partial set
//! with every layer sharing otherwise); the rest is staged from the mapped file as before.
//!
//! The policy itself is the pure `leleka_model_profile::placement` (the profile's mode, the allocation and the
//! decision); this module measures what it needs (free VRAM under the context budget, the bytes of every expert of the
//! bound model, the prompt path's borrowed tail), prints the numbers it used and the verdict, and hands the stack the
//! set to keep and the pace at which to read it from the mapped file.

use super::{
    Context, Error, ExpertTierConfig, ModelBinding, OriginalRankedExperts, Result, driver_error, original_cache_startup,
};
use leleka_cuda_driver::{
    Allocation, Budget, Catalog, ExpertResidency, KvSpec, MeasuredHost, ORIGINAL_VERIFY_MAX_PCIE_FETCHES, Placement,
    Residency, allocate_experts, decide,
};
use std::time::{Duration, Instant};

const MIB: usize = 1 << 20;

/// The set to keep and the pace to load it at.
pub(super) struct Resident {
    pub(super) ranked: OriginalRankedExperts,
    pub(super) pacer: Pacer,
}

/// Keeps a load of the mapped model file below a rate: after every expert the caller says how many bytes it read, and
/// the pacer sleeps until the average since the start is at or below the rate.
pub(super) struct Pacer {
    bytes_per_second: f64,
    started: Instant,
    read: f64,
    layer_bytes: Vec<usize>,
}

impl Pacer {
    pub(super) fn new(mib_per_second: u32, layer_bytes: Vec<usize>) -> Self {
        let bytes_per_second = f64::from(mib_per_second) * MIB as f64;
        Self { bytes_per_second, started: Instant::now(), read: 0.0, layer_bytes }
    }
    /// One expert of `layer` was read.
    pub(super) fn paced(&mut self, layer: usize) {
        self.read += self.layer_bytes[layer] as f64;
        let due = Duration::from_secs_f64(self.read / self.bytes_per_second);
        if let Some(wait) = due.checked_sub(self.started.elapsed()).filter(|wait| *wait > Duration::from_millis(2)) {
            std::thread::sleep(wait);
        }
    }
    pub(super) fn summary(&self) -> String {
        let seconds = self.started.elapsed().as_secs_f64();
        format!("{:.2} GiB in {seconds:.1} s", self.read / (MIB * 1024) as f64)
    }
}

/// What the stack knows about the KV session and the prompt path when it sizes the tier.
#[derive(Clone, Copy, Debug)]
pub(in crate::qwen_forward) struct Request {
    /// The prompt path's working bytes (the empty tail a resident cache keeps for its loan).
    pub(in crate::qwen_forward) prompt_tail_bytes: usize,
    /// What the KV session costs per token of the context, and the VRAM it holds already (at the serving geometry).
    pub(in crate::qwen_forward) kv: KvSpec,
    pub(in crate::qwen_forward) kv_placed_bytes: u64,
    /// The context the user chose at launch (the serving context's cells the KV session was sized for).
    pub(in crate::qwen_forward) context_tokens: u64,
}

/// The placement values of the model on this host: the operator's profile file, else the shipped profile of the kernel
/// set that suits the measured host (compute capability, VRAM, RAM), else the kernel set's compiled values.
pub(super) fn profile_placement(
    binding: &ModelBinding,
    context: &Context<'_>,
    config: &ExpertTierConfig,
) -> Result<Placement> {
    let mut catalog = Catalog::shipped();
    if let Some(path) = &config.model_profile {
        let text = std::fs::read_to_string(path).map_err(|_| Error::InputRead)?;
        catalog.add(&text).map_err(|_| Error::InvalidDimension)?;
    }
    let facts = leleka_memory::HostFacts::probe(&leleka_memory_os::HostProc::default());
    let host = MeasuredHost {
        compute_capability: context.compute_capability().map_err(|e| driver_error(&e))?,
        vram_mib: (context.memory_info().map_err(|e| driver_error(&e))?.1 / MIB) as u32,
        ram_gib: (facts.effective_total().unwrap_or(0) >> 30) as u32,
    };
    let placement = catalog.placement_for(binding.serving().kernel_set, &[], host);
    note(&format!("expert placement profile: {placement:?} for {host:?}"));
    Ok(placement)
}

/// `Some` when the tier keeps a computed set of routed experts resident: the profile's mode (or the operator's test
/// override), the allocation of the free VRAM after the KV of the requested context and the working buffers. `None`:
/// the operator's hot subset, as before.
pub(super) fn choose(
    binding: &ModelBinding,
    context: &Context<'_>,
    config: &ExpertTierConfig,
    request: Request,
) -> Result<Option<Resident>> {
    let placement = profile_placement(binding, context, config)?;
    let mode = config.residency_override.unwrap_or(placement.expert_residency);
    if !computed_placement_applies(mode, config) {
        return Ok(None);
    }
    let geometry = original_cache_startup::Geometry::from_binding(binding)?;
    let slot_bytes = geometry.slot_bytes()?;
    let budget = measure((&placement, context), config, request, (&geometry, &slot_bytes))?;
    let allocation = allocate_experts(&budget).map_err(|refusal| {
        note(&format!("expert placement refused: {refusal}"));
        Error::InputAllocation
    })?;
    let decision = decide(mode, &allocation);
    note(&allocation.report(verdict(decision, &allocation)));
    let rate = config.warm_rate_override_mib_s.unwrap_or(placement.warm_rate_mib_s);
    match decision {
        Residency::Computed(resident) => Ok(Some(Resident {
            ranked: OriginalRankedExperts::first(geometry.shape, resident),
            pacer: Pacer::new(rate, geometry.layer_bytes),
        })),
        Residency::Operator => Ok(None),
        Residency::Refused => Err(Error::InputAllocation),
    }
}

/// The computed placement is off for a `subset` profile and when the operator fixed the slot count or the per-layer
/// plan.
fn computed_placement_applies(mode: ExpertResidency, config: &ExpertTierConfig) -> bool {
    if mode == ExpertResidency::Subset {
        return false;
    }
    let fixed = config.slots > 0 || config.per_layer;
    if fixed {
        note("the operator fixed the slot count or the per-layer plan: the computed expert placement is not used");
    }
    !fixed
}

fn verdict(decision: Residency, allocation: &Allocation) -> &'static str {
    match decision {
        Residency::Computed(_) if allocation.is_complete() => "keeping every routed expert resident; nothing is staged",
        Residency::Computed(_) => "keeping a partial set resident, equal per layer; the rest is staged over PCIe",
        Residency::Operator => "no room for a computed set; the operator's hot subset and staging apply",
        Residency::Refused => "refused: the profile asks for every expert resident and they do not fit",
    }
}

/// What the device and the bound model say: the free VRAM under the context budget, the KV already placed and what the
/// profile asks of it, and the bytes of the experts, the prompt tail and the staging blobs.
fn measure<'a>(
    (placement, context): (&Placement, &Context<'_>),
    config: &ExpertTierConfig,
    request: Request,
    (geometry, slot_bytes): (&original_cache_startup::Geometry, &'a [u64]),
) -> Result<Budget<'a>> {
    let free = original_cache_startup::usable_room(
        context.memory_info().map_err(|e| driver_error(&e))?.0,
        context.budget_bytes(),
        context.allocated_bytes(),
    );
    let mib = |bytes: usize| (bytes / MIB) as u64;
    let kv_placed_mib = request.kv_placed_bytes / MIB as u64;
    Ok(Budget {
        free_mib: mib(free),
        kv_placed_mib,
        kv: request.kv,
        context_tokens: request.context_tokens,
        weights_and_buffers_mib: mib(context.allocated_bytes()).saturating_sub(kv_placed_mib),
        layer_slot_bytes: slot_bytes,
        experts_per_layer: geometry.shape.experts,
        prompt_tail_bytes: geometry.tail_slots(request.prompt_tail_bytes).saturating_mul(geometry.max_blob) as u64,
        staging_bytes: ORIGINAL_VERIFY_MAX_PCIE_FETCHES.saturating_mul(geometry.max_blob) as u64,
        reserve_mib: (config.reserve_mib + config.decode_reserve_mib) as u64,
        safety_margin_mib: u64::from(placement.safety_margin_mib),
    })
}

pub(super) fn note(text: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {text}");
}

pub(super) fn note_warmed(filled: usize, pacer: &Pacer) {
    note(&format!("expert residency: {filled} experts read from the mapped file at a paced rate, {}", pacer.summary()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pacer_keeps_the_average_read_rate_at_or_below_the_rate() {
        // 4 experts of 1 MiB at 100 MiB/s take at least 40 ms
        let mut pacer = Pacer::new(100, vec![MIB]);
        let started = Instant::now();
        for _ in 0..4 {
            pacer.paced(0);
        }
        assert!(started.elapsed() >= Duration::from_millis(36), "{:?}", started.elapsed());
        assert!(pacer.summary().starts_with("0.00 GiB in 0."));
    }

    #[test]
    fn a_pace_far_above_the_reads_never_sleeps() {
        let mut pacer = Pacer::new(65_536, vec![MIB, 2 * MIB]);
        let started = Instant::now();
        for layer in [0, 1, 0, 1] {
            pacer.paced(layer);
        }
        assert!(started.elapsed() < Duration::from_millis(20));
    }
}
