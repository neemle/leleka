//! Opens a scoped source loan (RoutedMoeSourceScope) for one routed expert of one layer, taken from shard 0
//! with its source fence, so the expert matrices can be read under a single fence.

use super::{BindingError, LayerRole, Qwen4ExpArtifact, RoutedMoeSourceScope, TensorRole};

impl Qwen4ExpArtifact {
    pub fn begin_routed_moe_source(
        &mut self,
        layer: u32,
        expert: u32,
    ) -> Result<RoutedMoeSourceScope<'_>, BindingError> {
        if layer >= self.topology.block_count || expert >= self.topology.expert_count {
            return Err(BindingError::Range("routed_moe_source"));
        }
        let layer = u8::try_from(layer).map_err(|_| BindingError::Range("layer"))?;
        let gate = self
            .roles
            .get(&TensorRole::Layer { layer, role: LayerRole::FfnGateExperts })
            .ok_or(BindingError::Role("not_present"))?;
        if gate.shard != 0 {
            return Err(BindingError::Geometry("routed_moe_source_shard"));
        }
        let tensor_number = gate.tensor_number;
        let file = self.expert_override.as_mut().unwrap_or(&mut self.shards[0]);
        let source = file.begin_source_fence(tensor_number).map_err(BindingError::Io)?;
        Ok(RoutedMoeSourceScope {
            source,
            roles: &self.roles,
            layer,
            expert,
            expert_count: self.topology.expert_count,
            resident_experts: self.resident_experts.as_ref(),
        })
    }
}
