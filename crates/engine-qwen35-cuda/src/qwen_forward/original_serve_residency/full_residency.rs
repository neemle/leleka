//! The computed default for where the routed experts live: every one of them stays in VRAM when the fit check against
//! the measured free VRAM says so, else the hot subset with staging stays as it was.
//!
//! The policy itself is the pure `leleka_model_profile::placement` (the profile's mode, the fit and the decision);
//! this module measures what it needs (free VRAM under the context budget, the bytes of every expert of the bound
//! model, the prompt path's borrowed tail), prints the numbers it used and the verdict, and hands the stack the set to
//! keep (every pair, in file order) and the pace at which to read it from the mapped file.

use super::{
    Context, Error, ExpertTierConfig, ModelBinding, OriginalRankedExperts, Result, driver_error, original_cache_startup,
};
use leleka_cuda_driver::{
    ExpertResidency, FitInputs, ORIGINAL_VERIFY_MAX_PCIE_FETCHES, Residency, decide, expert_fit,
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
        Self { bytes_per_second: f64::from(mib_per_second) * MIB as f64, started: Instant::now(), read: 0.0, layer_bytes }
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

/// `Some` when every routed expert is to stay resident: the profile's mode (or the operator's test override), the
/// fit of the experts and the prompt tail next to what is already placed. `None`: the hot subset, as before.
pub(super) fn choose(
    binding: &ModelBinding,
    context: &Context<'_>,
    config: &ExpertTierConfig,
    prompt_tail_bytes: usize,
) -> Result<Option<Resident>> {
    let placement = binding.serving().kernel_set.placement;
    let mode = config.residency_override.unwrap_or(placement.expert_residency);
    if mode == ExpertResidency::Subset {
        return Ok(None);
    }
    if config.slots > 0 || config.per_layer {
        note("the operator fixed the slot count or the per-layer plan: every expert is not kept resident by policy");
        return Ok(None);
    }
    let geometry = original_cache_startup::Geometry::from_binding(binding)?;
    let free = original_cache_startup::usable_room(
        context.memory_info().map_err(|e| driver_error(&e))?.0,
        context.budget_bytes(),
        context.allocated_bytes(),
    );
    let mib = |bytes: usize| (bytes.div_ceil(MIB)) as u64;
    let inputs = FitInputs {
        free_mib: (free / MIB) as u64,
        placed_mib: (context.allocated_bytes() / MIB) as u64,
        experts_mib: mib(geometry.experts_bytes()?),
        prompt_tail_mib: mib(geometry.tail_slots(prompt_tail_bytes).saturating_mul(geometry.max_blob)),
        staging_mib: mib(ORIGINAL_VERIFY_MAX_PCIE_FETCHES.saturating_mul(geometry.max_blob)),
        reserve_mib: (config.reserve_mib + config.decode_reserve_mib) as u64,
        safety_margin_mib: u64::from(placement.safety_margin_mib),
    };
    let verdict = expert_fit(&inputs);
    let decision = decide(mode, &verdict);
    note(&verdict.report(match decision {
        Residency::AllResident => "keeping every routed expert resident; nothing is staged over PCIe",
        Residency::HotSubset => "keeping a hot subset resident; the rest is staged over PCIe",
        Residency::Refused => "refused: the profile asks for every expert resident and they do not fit",
    }));
    match decision {
        Residency::AllResident => {
            let rate = config.warm_rate_override_mib_s.unwrap_or(placement.warm_rate_mib_s);
            Ok(Some(Resident {
                ranked: OriginalRankedExperts::all(geometry.shape),
                pacer: Pacer::new(rate, geometry.layer_bytes),
            }))
        }
        Residency::HotSubset => Ok(None),
        Residency::Refused => Err(Error::InputAllocation),
    }
}

fn note(text: &str) {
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
