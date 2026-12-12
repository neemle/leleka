//! Router and shared-expert operands of the Original verifier window, shared with the MoE cache.
//!
//! The window reads the router matrix and the shared expert (gate, up, down and the shared scalar) of all
//! layers of the model at once, in place, for the whole decode phase. It holds them as shared handles (`DeviceRef`),
//! so the assembly does not borrow the cache and an entry the cache evicts stays alive while it is held. The prompt
//! path loads exactly the same raw tensors layer by layer (`original_shared_layer`); `ensure_original_verify_shared`
//! runs that loader for every layer and then proves all four tensors of every layer are resident together (a load of
//! a later layer may not have evicted an earlier one), and `original_verify_moe` hands them out. Nothing is copied or
//! re-encoded: the routed experts are not here (the verifier's expert tier is the pool callback).
use super::{EncodedWeight, Error, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Result, driver_error};
use crate::qwen_forward::original_serve_verifier::VerifyWeights;
use crate::qwen_forward::{
    contract::LayerId,
    dense_weight_cache::DenseWeightCache,
};
use leleka_cuda_driver::{DeviceRef, OriginalVerifyGeometry, OriginalVerifyMoeBinding, OriginalVerifyMoeLayerWeights};

/// Descriptors of one layer's shared gate, up, down and the shared scalar, in that order.
pub(in crate::qwen_forward) type SharedKeys = Vec<[MoeWeightDescriptor; 4]>;

impl<'ctx> MoeWeightCache<'ctx> {
    /// Make the shared expert tensors of every layer resident together. Misses fill from the model through the
    /// cache's own loader; hits only refresh their LRU age.
    pub(in crate::qwen_forward) fn ensure_original_verify_shared(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<SharedKeys> {
        self.validate(binding, self.context)?;
        let layers = binding.layer_count();
        let mut all = Vec::new();
        all.try_reserve_exact(layers as usize).map_err(|_| Error::InputAllocation)?;
        for layer in 0..u64::from(layers) {
            let id = LayerId::new(layer, binding.identity().layer_dimension())?;
            all.push(self.original_shared_layer(binding, id)?);
        }
        for keys in &all {
            if keys.iter().any(|key| !self.main.contains_key(key)) {
                return Err(Error::InputAllocation);
            }
        }
        Ok(all)
    }

    /// A shared handle to the raw tensor of `key`: one reference-count increment, no copy.
    fn raw_shared(&self, key: &MoeWeightDescriptor) -> Result<DeviceRef<'ctx>> {
        let entry = self.main.get(key).ok_or(Error::IdentityMismatch)?;
        if entry.charged_bytes != key.bytes {
            return Err(Error::IdentityMismatch);
        }
        match &entry.weight {
            EncodedWeight::Raw(buffer) => Ok(buffer.clone()),
            _ => Err(Error::IdentityMismatch),
        }
    }
    fn verify_moe_layer(
        &self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        layer: usize,
        keys: &[MoeWeightDescriptor; 4],
    ) -> Result<OriginalVerifyMoeLayerWeights<'ctx>> {
        if keys.iter().any(|key| key.layer as usize != layer) {
            return Err(Error::IdentityMismatch);
        }
        Ok(OriginalVerifyMoeLayerWeights {
            router: dense.router_handle(binding, layer as u32)?,
            gate_inp_shexp: self.raw_shared(&keys[3])?,
            gate_shexp: self.raw_shared(&keys[0])?,
            gate_shexp_type: keys[0].raw_kind,
            up_shexp: self.raw_shared(&keys[1])?,
            up_shexp_type: keys[1].raw_kind,
            down_shexp: self.raw_shared(&keys[2])?,
            down_shexp_type: keys[2].raw_kind,
        })
    }
}

impl<'a, 'ctx> VerifyWeights<'a, 'ctx> {
    /// The router and shared-expert operands of every layer plus the routed experts' formats.
    pub(in crate::qwen_forward) fn original_verify_moe(
        &self,
        binding: &ModelBinding,
        geometry: &OriginalVerifyGeometry,
    ) -> Result<OriginalVerifyMoeBinding<'ctx>> {
        let (moe, dense, shared) = (self.moe, self.dense, self.shared);
        moe.validate(binding, moe.context)?;
        if shared.len() != binding.layer_count() as usize {
            return Err(Error::InvalidLayer);
        }
        let mut layers = Vec::new();
        layers.try_reserve_exact(shared.len()).map_err(|_| Error::InputAllocation)?;
        for (layer, keys) in shared.iter().enumerate() {
            layers.push(moe.verify_moe_layer(binding, dense, layer, keys)?);
        }
        OriginalVerifyMoeBinding::new(moe.context, geometry, layers, self.formats.clone()).map_err(driver_error)
    }
}
