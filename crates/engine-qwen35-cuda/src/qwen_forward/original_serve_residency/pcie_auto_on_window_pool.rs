//! `PcieAutoPolicy` on the window pool (`LELEKA_ORIGINAL_SERVE_PCIE_AUTO`): started at the first round, fed with the
//! CPU pool's time after every group, moved at the round boundary. The policy is `pcie_auto_policy`; nothing here
//! runs with the switch off.

use super::super::original_serve_config::ExpertBlobSizes;
use super::pcie_auto_policy::{PcieAutoInputs, PoolWork};
use super::{GpuExpertPool, ModelBinding, PcieAutoPolicy, pcie_auto_policy};

/// The mean routed-expert blob size over the layers (Strata: the sum of `blob_bytes(l)` over `n_layers`); 0 when the
/// layout cannot be read.
fn mean_blob_bytes(binding: &ModelBinding) -> f64 {
    let Ok(blobs) = ExpertBlobSizes::from_binding(binding) else { return 0.0 };
    let layers = binding.routed_shape().layers;
    let total: usize = (0..layers).filter_map(|layer| blobs.blob_bytes(layer)).sum();
    total as f64 / layers as f64
}

impl GpuExpertPool<'_, '_, '_> {
    /// Once, at the first round: the controller, when the switch is on and the tier stages anything over PCIe.
    pub(super) fn start_pcie_auto_policy(&mut self) {
        let Some(link_gbps) = self.state.pcie_link_gbps else { return };
        if self.pcie_num == 0 {
            eprintln!("leleka-serve PCIe share: PCIE_AUTO is on but the tier stages nothing over PCIe (pcie_num 0)");
            return;
        }
        let inputs = PcieAutoInputs { link_gbps, blob_bytes: mean_blob_bytes(self.binding) };
        eprintln!(
            "leleka-serve PCIe share: LELEKA_ORIGINAL_SERVE_PCIE_AUTO on, start pcie_frac {:.2} (pcie_num {}), \
             link {:.1} GB/s, expert blob {:.0} bytes (mean); first update after {} decode rounds",
            f64::from(self.pcie_num) / 256.0,
            self.pcie_num,
            inputs.link_gbps,
            inputs.blob_bytes,
            pcie_auto_policy::FIRST_WINDOW_ROUNDS,
        );
        if self.state.pcie_lag.is_some() || self.state.pcie_auto.is_some() {
            eprintln!("leleka-serve PCIe share: LELEKA_PCIE_AUTO is shadowed by LELEKA_ORIGINAL_SERVE_PCIE_AUTO");
        }
        self.state.pcie_auto_policy = Some(PcieAutoPolicy::new(inputs, self.pcie_num));
    }
    /// After a group the CPU pool computed: its dispatch time and expert count join the running round.
    pub(super) fn note_cpu_pool_work(&mut self) {
        let Some(auto) = self.state.pcie_auto_policy.as_mut() else { return };
        let sample = self.cpu.last_group_sample();
        auto.note_group(PoolWork { micros: sample.elapsed.as_secs_f64() * 1e6, experts: sample.experts as u64 });
    }
    /// A round boundary: the controller may move the share; the move is printed.
    pub(super) fn end_pcie_round(&mut self) {
        let link_gbps = self.state.pcie_link_gbps.unwrap_or_default();
        let Some(auto) = self.state.pcie_auto_policy.as_mut() else { return };
        let was = auto.pcie_num();
        if let Some(change) = auto.end_round() {
            eprintln!("{}", change.operator_line((was, link_gbps), !auto.live()));
        }
    }
}
