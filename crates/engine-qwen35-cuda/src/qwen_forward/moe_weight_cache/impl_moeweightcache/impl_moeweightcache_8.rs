//! Moved out of the parent module by STRA-338: impl MoeWeightCache (8).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room(charged_bytes)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let weight = if let Some((format, expected)) = dual {
                let owner = match self.context.mmq_weights(format, &bytes) {
                    Ok(owner) => owner,
                    Err(error) => {
                        if self.context.is_poisoned() {
                            self.failed.set(true);
                        }
                        return Err(driver_error(error));
                    }
                };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(bytes.len() as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    /// Selected scoped cold GU only. The genuine final source block transfers
    /// its storage at the original role point; hits keep the original policy.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn main_entry_owned_gate_up(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room(charged_bytes)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let raw_bytes = bytes.len();
            let weight = if let Some((format, expected)) = dual {
                let kind = match key.raw_kind {
                    18 => leleka_cuda_driver::RoutedFormat::IQ3_XXS,
                    22 => leleka_cuda_driver::RoutedFormat::IQ2_S,
                    _ => return Err(Error::InvalidDimension),
                };
                let shape = leleka_cuda_driver::ProjectionSpec {
                    kind: leleka_cuda_driver::ProjectionKind::Routed(kind),
                    rows: key.rows,
                    columns: key.columns,
                };
                let owner =
                    match self
                        .context
                        .mmq_weights_owned_gate_up(shape, format, bytes.into_vec())
                    {
                        Ok(owner) => owner,
                        Err(error) => {
                            if self.context.is_poisoned() {
                                self.failed.set(true);
                            }
                            return Err(driver_error(error));
                        }
                    };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(raw_bytes as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    /// Fill through the original cache policy, then retain actual immutable
    /// cache/weight/failure-cell loans for the complete closed consumer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn with_matrix_routed_source<'source, 'group, T>(
        &mut self,
        binding: &ModelBinding,
        source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        member: usize,
        role: MoeMatrixRole,
        consume: impl FnOnce(
            CachedMoeMatrix<'_, 'ctx>,
            &RoutedSourceHealth<'_, 'ctx>,
            &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        if !self.uses_direct_native_down_packets() {
            return Err(Error::IdentityMismatch);
        }
        source.validate_binding(binding).map_err(binding_error)?;
        let key = source.descriptor(member, role).map_err(binding_error)?;
        if let Some(adaptive) = &self.adaptive
            && key.expert.is_some()
        {
            let matrix = adaptive
                .matrix(binding, key)?
                .ok_or(Error::Unsupported(super::super::super::contract::Stage::MoeExpert))?;
            let health = RoutedSourceHealth {
                binding: &self.binding,
                context: self.context,
                failed: &self.failed,
            };
            return consume(matrix, &health, source);
        }
        // The temporary returned view ends here. No cache fill/eviction occurs
        // while the consumer below holds actual cache fields immutably.
        let read = || {
            Ok(source
                .block(member, role)
                .map_err(binding_error)?
                .into_bytes())
        };
        let _ =
            if key.expert.is_some() && matches!(key.role, 0 | 1) && matches!(key.raw_kind, 18 | 22)
            {
                self.main_entry_owned_gate_up(key, read)?
            } else {
                self.main_entry(key, read)?
            };
        self.validate(binding, self.context)?;
        let entry = self.main.get(&key).ok_or(Error::IdentityMismatch)?;
        let matrix = match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        };
        let health = RoutedSourceHealth {
            binding: &self.binding,
            context: self.context,
            failed: &self.failed,
        };
        consume(matrix, &health, source)
    }
}
