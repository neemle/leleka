//! The expert tier of a model without native CPU expert kernels (`KernelSet::cpu_expert_tier` is false): the GPU
//! computes every routed expert, from the VRAM cache or staged over PCIe. Where the operator set nothing the tier is
//! on and stages every miss; a tier that would leave a miss to the CPU is refused by name while the stack opens,
//! instead of failing the first request.

use super::ExpertTierConfig;
use crate::settings::MemorySettings;
use leleka_cuda_driver::KernelSet;

/// The staging share at which every miss is staged over PCIe, in 256ths.
const EVERY_MISS: u32 = 256;

/// What the opened VRAM expert cache covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheCover {
    /// The tier is off, or no slot fits.
    Absent,
    SomeExperts,
    /// Every routed expert of every layer has a slot: nothing is ever missed.
    EveryExpert,
}

impl ExpertTierConfig {
    /// The configuration for a model served by `kernel_set`: where the operator set nothing, a model without CPU expert
    /// kernels takes the automatic slot count and stages every missed expert over PCIe.
    pub(crate) fn for_kernel_set(mut self, kernel_set: &KernelSet) -> Self {
        self.cpu_expert_tier = kernel_set.cpu_expert_tier;
        if self.cpu_expert_tier {
            return self;
        }
        if !self.slots_set && self.profile.is_none() {
            self.slots = -1;
        }
        if !self.pcie_frac_set {
            self.pcie_frac = 1.0;
        }
        self
    }

    /// Why the model of `kernel_set` cannot be served by this tier over a cache that covers `cover`; `None`: it can.
    pub(crate) fn refusal(&self, kernel_set: &KernelSet, memory: &MemorySettings, cover: CacheCover) -> Option<String> {
        if kernel_set.cpu_expert_tier {
            return None;
        }
        let reason = match cover {
            CacheCover::EveryExpert => return None,
            CacheCover::Absent => "the VRAM expert cache is off or has no room for a slot: unset \
                 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS, free VRAM or lower --context-tokens"
                .to_owned(),
            CacheCover::SomeExperts => format!(
                "the VRAM expert cache does not hold every expert and {} would leave missed experts to the CPU: \
                 unset it",
                self.cpu_leg_switch(memory)?
            ),
        };
        Some(format!(
            "{} has no CPU expert kernels, so the GPU must compute every routed expert; {reason}",
            kernel_set.id
        ))
    }

    /// The switch that would hand a missed expert to the CPU, if one is set.
    fn cpu_leg_switch(&self, memory: &MemorySettings) -> Option<&'static str> {
        let switches = [
            (self.pcie_num() < EVERY_MISS, "LELEKA_ORIGINAL_SERVE_PCIE_FRAC below 1"),
            (self.pcie_auto_policy.is_some(), "LELEKA_ORIGINAL_SERVE_PCIE_AUTO"),
            (memory.pcie_auto_on || memory.pcie_auto_lag, "LELEKA_PCIE_AUTO"),
            (memory.pcie_locked_only, "LELEKA_PCIE_LOCKED_ONLY"),
        ];
        switches.into_iter().find_map(|(set, name)| set.then_some(name))
    }
}

#[cfg(test)]
mod tests;
