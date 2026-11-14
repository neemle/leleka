//! Methods of `MoeWeightCache`: `main_entry`, `main_entry_owned_gate_up`, `with_matrix_routed_source`, `source_healt...
//! Split out of `moe_weight_cache_methods` to keep its files under the line limit.

use super::{
    CachedMoeMatrix, DeviceRef, EncodedWeight, Entry, Error, MmqFormat, MmqWeights, ModelBinding, MoeMatrixRole,
    MoeWeightCache, MoeWeightDescriptor, PreparedUpdates, Result, RoutedSourceHealth, SourceMatrix, binding_error,
    driver_error,
};

#[path = "moe_cache_main_entry_routed_source/fill_fns.rs"]
pub(super) mod fill_fns;
use fill_fns::Room;

impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        self.fill_main_entry(key, Room::Unprotected, Self::build_weight_plain, read)
    }
    /// Selected scoped cold GU only. The genuine final source block transfers
    /// its storage at the original role point; hits keep the original policy.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn main_entry_owned_gate_up(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        self.fill_main_entry(key, Room::Unprotected, Self::build_weight_owned_gate_up, read)
    }
    /// Fill through the original cache policy, then retain actual immutable
    /// cache/weight/failure-cell loans for the complete closed consumer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn with_matrix_routed_source<'source, 'group, T>(
        &mut self,
        binding: &ModelBinding,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        matrix: SourceMatrix,
        consume: impl FnOnce(
            CachedMoeMatrix<'_, 'ctx>,
            &RoutedSourceHealth<'_, 'ctx>,
            &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        let SourceMatrix { member, role } = matrix;
        self.validate(binding, self.context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        source.validate_binding(binding).map_err(binding_error)?;
        let key = source.descriptor(member, role).map_err(binding_error)?;
        if let Some(matrix) = self.adaptive_source_matrix(binding, key)? {
            return consume(matrix, &self.source_health(), source);
        }
        self.fill_routed_source(key, member, role, source)?;
        self.validate(binding, self.context)?;
        let matrix = self.resident_matrix(key)?;
        consume(matrix, &self.source_health(), source)
    }
    fn source_health(&self) -> RoutedSourceHealth<'_, 'ctx> {
        RoutedSourceHealth { binding: &self.binding, context: self.context, failed: &self.failed }
    }
    /// The adaptive slot's matrix of an expert descriptor; no cache fill or eviction can happen on this path.
    fn adaptive_source_matrix(
        &self,
        binding: &ModelBinding,
        key: MoeWeightDescriptor,
    ) -> Result<Option<CachedMoeMatrix<'_, 'ctx>>> {
        let Some(adaptive) = &self.adaptive else {
            return Ok(None);
        };
        if key.expert.is_none() {
            return Ok(None);
        }
        adaptive
            .matrix(binding, key)?
            .ok_or(Error::Unsupported(super::super::super::contract::Stage::MoeExpert))
            .map(Some)
    }
    /// The temporary returned view ends here. No cache fill/eviction occurs
    /// while the consumer holds actual cache fields immutably.
    fn fill_routed_source(
        &mut self,
        key: MoeWeightDescriptor,
        member: usize,
        role: MoeMatrixRole,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
    ) -> Result<()> {
        let read = || Ok(source.block(member, role).map_err(binding_error)?.into_bytes());
        let _ = if key.expert.is_some() && matches!(key.role, 0 | 1) && matches!(key.raw_kind, 18 | 22) {
            self.main_entry_owned_gate_up(key, read)?
        } else {
            self.main_entry(key, read)?
        };
        Ok(())
    }
    fn resident_matrix(&self, key: MoeWeightDescriptor) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
}
