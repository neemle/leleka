//! Actor-owned immutable encoded weights. Recurrence/checkpoints never own this cache.
use super::contract::{Error, Result};
use super::qsa_index::{binding_error, driver_error};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, ModelBinding, MoeExpertSelection, MoeExpertWeights, MoeMatrixRole,
    MoeWeightDescriptor, MtpKind, MtpRole,
};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::cell::Cell;
use std::collections::HashMap;

pub(crate) const WORKING_RESERVE: usize = 128 * 1024 * 1024;
const MAIN_LIMIT: usize = 24 * 1024 * 1024 * 1024;
const MTP_DENSE_LIMIT: usize = 116_099_072;

/// Exact production admission predicate; overflow always refuses.
pub(super) fn room_fits(allocated: usize, budget: usize, main_bytes: usize, extra: usize) -> bool {
    allocated
        .checked_add(extra)
        .and_then(|n| n.checked_add(WORKING_RESERVE))
        .is_some_and(|n| n <= budget)
        && main_bytes
            .checked_add(extra)
            .is_some_and(|n| n <= MAIN_LIMIT)
}
pub(super) fn oldest_weight(
    entries: impl Iterator<Item = (MoeWeightDescriptor, u64)>,
) -> Option<MoeWeightDescriptor> {
    entries.min_by_key(|(_, age)| *age).map(|(key, _)| key)
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct WeightCacheCounters {
    pub hits: u64,
    pub misses: u64,
    pub read_bytes: u64,
    pub upload_bytes: u64,
    pub eviction_bytes: u64,
}
struct Entry<'ctx> {
    buffer: DeviceBuffer<'ctx>,
    age: u64,
}
struct Dense<'ctx> {
    role: MtpRole,
    kind: MtpKind,
    rows: usize,
    columns: usize,
    buffer: DeviceBuffer<'ctx>,
    f32: Option<Box<[f32]>>,
}
pub(crate) struct MoeWeightCache<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    main: HashMap<MoeWeightDescriptor, Entry<'ctx>>,
    main_bytes: usize,
    age: u64,
    failed: Cell<bool>,
    bank: Option<DeviceBuffer<'ctx>>,
    dense: Vec<Dense<'ctx>>,
    counters: WeightCacheCounters,
    mtp_hits: Cell<u64>,
}
impl<'ctx> MoeWeightCache<'ctx> {
    pub(super) fn note_transport_failure(&self) {
        self.failed.set(true);
    }
    pub(crate) fn new(binding: &ModelBinding, context: &'ctx Context<'ctx>) -> Result<Self> {
        let mut cache = Self {
            context,
            binding: binding.identity(),
            main: HashMap::new(),
            main_bytes: 0,
            age: 0,
            failed: Cell::new(false),
            bank: None,
            dense: Vec::new(),
            counters: WeightCacheCounters::default(),
            mtp_hits: Cell::new(0),
        };
        cache.room(0)?;
        if binding.has_mtp() {
            let pack = binding.mtp_weights().map_err(binding_error)?;
            cache.room(707_788_800 + MTP_DENSE_LIMIT)?;
            let data = pack.expert_bank(binding).map_err(binding_error)?;
            let bank = cache.upload(&data)?;
            cache.bank = Some(bank);
            drop(data);
            cache.counters.misses = cache.counters.misses.saturating_add(1);
            let mut total = 0usize;
            for role in pack.dense_roles(binding).map_err(binding_error)? {
                let rows = pack.dense_complete(binding, role).map_err(binding_error)?;
                total = total
                    .checked_add(rows.bytes().len())
                    .ok_or(Error::Overflow)?;
                if total > MTP_DENSE_LIMIT {
                    return Err(Error::InvalidDimension);
                }
                let f32 = if rows.kind() == MtpKind::F32 {
                    let mut values = Vec::new();
                    values
                        .try_reserve_exact(rows.bytes().len() / 4)
                        .map_err(|_| Error::InputAllocation)?;
                    for word in rows.bytes().as_chunks::<4>().0 {
                        values.push(f32::from_le_bytes(*word));
                    }
                    Some(values.into_boxed_slice())
                } else {
                    None
                };
                let buffer = cache.upload(rows.bytes())?;
                cache
                    .dense
                    .try_reserve(1)
                    .map_err(|_| Error::InputAllocation)?;
                cache.counters.misses = cache.counters.misses.saturating_add(1);
                cache.dense.push(Dense {
                    role,
                    kind: rows.kind(),
                    rows: rows.rows(),
                    columns: rows.columns(),
                    buffer,
                    f32,
                });
            }
        }
        Ok(cache)
    }
    pub(crate) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(crate) fn prepare_step(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<()> {
        self.validate(binding, context)?;
        self.room(0)
    }
    fn room(&mut self, extra: usize) -> Result<()> {
        loop {
            if room_fits(
                self.context.allocated_bytes(),
                self.context.budget_bytes(),
                self.main_bytes,
                extra,
            ) {
                return Ok(());
            }
            let key = oldest_weight(self.main.iter().map(|(key, entry)| (*key, entry.age)))
                .ok_or(Error::InputAllocation)?;
            let entry = self.main.remove(&key).ok_or(Error::IdentityMismatch)?;
            if entry.buffer.release().is_err() {
                self.failed.set(true);
                return Err(Error::CudaExecution);
            }
            self.main_bytes = self
                .main_bytes
                .checked_sub(key.bytes)
                .ok_or(Error::Overflow)?;
            self.counters.eviction_bytes = self
                .counters
                .eviction_bytes
                .saturating_add(key.bytes as u64);
        }
    }
    fn upload(&mut self, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut buffer = match self.context.allocate(bytes.len()) {
            Ok(buffer) => buffer,
            Err(error) => {
                self.failed.set(true);
                return Err(driver_error(error));
            }
        };
        if buffer.copy_from(bytes).is_err() {
            self.failed.set(true);
            let _ = buffer.release();
            return Err(Error::CudaExecution);
        }
        self.counters.read_bytes = self.counters.read_bytes.saturating_add(bytes.len() as u64);
        self.counters.upload_bytes = self
            .counters
            .upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(buffer)
    }
    fn main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if self.main.contains_key(&key) {
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            self.room(key.bytes)?;
            self.main
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let buffer = self.upload(&bytes)?;
            self.main_bytes = self
                .main_bytes
                .checked_add(key.bytes)
                .ok_or(Error::Overflow)?;
            self.main.insert(
                key,
                Entry {
                    buffer,
                    age: self.age,
                },
            );
        }
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(&entry.buffer)
    }
    pub(crate) fn matrix(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding
            .moe_weight_descriptor(weights, selection, role)
            .map_err(binding_error)?;
        self.main_entry(key, || {
            let block = binding
                .moe_expert_block(weights, selection, role, 0, key.rows)
                .map_err(binding_error)?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(key.bytes)
                .map_err(|_| Error::InputAllocation)?;
            bytes.extend_from_slice(block.bytes());
            Ok(bytes.into_boxed_slice())
        })
    }
    pub(crate) fn shared_scalar(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding
            .moe_shared_scalar_descriptor(weights)
            .map_err(binding_error)?;
        self.main_entry(key, || {
            binding.moe_shared_scalar(weights).map_err(binding_error)
        })
    }
    pub(crate) fn mtp_bank(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, context)?;
        binding
            .mtp_weights()
            .map_err(binding_error)?
            .validate_sources(binding)
            .map_err(binding_error)?;
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        self.bank.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn mtp_matrix(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        role: MtpRole,
    ) -> Result<(MtpKind, usize, usize, &DeviceBuffer<'ctx>)> {
        self.validate(binding, context)?;
        let pack = binding.mtp_weights().map_err(binding_error)?;
        pack.validate_sources(binding).map_err(binding_error)?;
        let entry = self
            .dense
            .iter()
            .find(|e| e.role == role)
            .ok_or(Error::IdentityMismatch)?;
        if pack.dense_shape(binding, role).map_err(binding_error)?
            != (entry.kind, entry.rows, entry.columns)
        {
            return Err(Error::IdentityMismatch);
        }
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        Ok((entry.kind, entry.rows, entry.columns, &entry.buffer))
    }
    pub(crate) fn mtp_f32(&self, binding: &ModelBinding, role: MtpRole) -> Result<&[f32]> {
        self.mtp_matrix(binding, self.context, role)?;
        self.dense
            .iter()
            .find(|e| e.role == role)
            .and_then(|e| e.f32.as_deref())
            .ok_or(Error::InvalidDimension)
    }
    pub(crate) fn counters(&self) -> WeightCacheCounters {
        let mut counters = self.counters;
        counters.hits = counters.hits.saturating_add(self.mtp_hits.get());
        counters
    }
    pub(crate) fn close(mut self) -> Result<()> {
        let mut failed = self.failed.get();
        for (_, entry) in self.main.drain() {
            failed |= entry.buffer.release().is_err();
        }
        for entry in self.dense.drain(..) {
            failed |= entry.buffer.release().is_err();
        }
        if let Some(bank) = self.bank.take() {
            failed |= bank.release().is_err();
        }
        if failed {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod cache_policy_sdet {
    use super::{MoeWeightDescriptor, oldest_weight, room_fits};
    use std::collections::HashMap;

    #[test]
    fn reserve_capacity_overflow_and_exact_lru_descriptor_are_enforced() {
        // Independent policy literals: 128 MiB scratch and 24 GiB main LRU.
        // These cases call the real admission predicate, without a fake CUDA
        // context or a manufactured verified model capability.
        for (allocated, budget, main, extra, expected) in [
            (0, 134_217_728, 0, 0, true),
            (0, 134_217_727, 0, 0, false),
            (1024, 134_218_752, 0, 0, true),
            (1024, 134_218_751, 0, 0, false),
            (1024, 134_219_264, 512, 512, true),
            (1024, 134_219_263, 512, 512, false),
            (25_769_803_776, 25_904_021_504, 25_769_803_776, 0, true),
            (25_769_803_775, 25_904_021_504, 25_769_803_775, 1, true),
            (25_769_803_775, usize::MAX, 25_769_803_775, 2, false),
            (0, usize::MAX, 25_769_803_776, 1, false),
            // Other retained allocations consume the same operator budget.
            (30_064_771_072, 30_064_771_072, 25_769_803_776, 0, false),
            // Distinct overflow stages must all refuse, rather than wrap.
            (usize::MAX, usize::MAX, 0, 1, false),
            (usize::MAX, usize::MAX, 0, 0, false),
            (0, usize::MAX, usize::MAX, 1, false),
        ] {
            assert_eq!(
                room_fits(allocated, budget, main, extra),
                expected,
                "allocated={allocated} budget={budget} main={main} extra={extra}"
            );
        }

        assert_eq!(oldest_weight(std::iter::empty()), None);
        // Literal closed matrix geometries. These are only cache metadata;
        // they do not bypass binding identity, descriptor or retained-FD checks.
        let routed = MoeWeightDescriptor {
            layer: 12,
            expert: Some(257),
            role: 0,
            raw_kind: 21,
            columns: 2560,
            rows: 640,
            bytes: 704_000,
        };
        let keys = [
            routed,
            MoeWeightDescriptor {
                layer: 13,
                ..routed
            },
            MoeWeightDescriptor {
                expert: Some(0),
                ..routed
            },
            MoeWeightDescriptor {
                expert: Some(511),
                ..routed
            },
            MoeWeightDescriptor { role: 1, ..routed },
            MoeWeightDescriptor {
                raw_kind: 18,
                bytes: 627_200,
                ..routed
            },
            MoeWeightDescriptor {
                expert: None,
                raw_kind: 13,
                bytes: 1_126_400,
                ..routed
            },
            MoeWeightDescriptor {
                role: 2,
                raw_kind: 42,
                columns: 640,
                rows: 2560,
                bytes: 460_800,
                ..routed
            },
            MoeWeightDescriptor {
                expert: None,
                role: 3,
                raw_kind: 30,
                rows: 1,
                bytes: 5120,
                ..routed
            },
        ];
        let mut ages: HashMap<_, _> = keys
            .into_iter()
            .enumerate()
            .map(|(i, key)| (key, (i + 1) as u64))
            .collect();
        assert_eq!(ages.len(), 9);
        assert_eq!(
            oldest_weight(ages.iter().map(|(key, age)| (*key, *age))),
            Some(routed)
        );
        // A route reorder that selects the same actual expert reuses its key.
        assert_eq!(ages.insert(routed, 20), Some(1));
        assert_eq!(ages.len(), 9);
        assert_eq!(
            oldest_weight(ages.iter().map(|(key, age)| (*key, *age))),
            Some(keys[1])
        );
        assert_eq!(ages.insert(keys[1], 21), Some(2));
        assert_eq!(
            oldest_weight(ages.iter().map(|(key, age)| (*key, *age))),
            Some(keys[2])
        );
        // Selection returns the complete original descriptor, including a
        // shared scalar role, and never just a route slot or expert number.
        assert_eq!(
            oldest_weight([(keys[7], 9), (keys[8], 1), (keys[3], 8)].into_iter()),
            Some(keys[8])
        );
    }
}
