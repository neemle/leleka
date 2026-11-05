//! Moved out of the parent module by STRA-338: impl Qwen4ExpArtifact, impl ResidentExpertBankLease, impl ResidentExpertBankMember.

#[allow(unused_imports)]
use super::*;

impl Qwen4ExpArtifact {
    /// Explicit fresh-owner load; called before publishing a selected binding.
    /// No tensor finite admission is performed on unused expert banks.
    pub fn load_resident_expert_source(
        &mut self,
    ) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        if self.topology.block_count != 48 || self.topology.expert_count != 512 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let mut plan = Vec::new();
        plan.try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut banks = Vec::new();
        banks
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        let metadata = plan
            .capacity()
            .checked_mul(size_of::<BankDescriptor>())
            .and_then(|v| v.checked_add(banks.capacity().checked_mul(size_of::<Bank>())?))
            .and_then(|v| v.checked_add(size_of::<ResidentExpertBank>() + 2 * size_of::<usize>()))
            .and_then(|v| v.checked_add(retention_metadata_bytes().ok()?))
            .ok_or(ResidentExpertSourceError::Geometry)?;
        let mut source_bytes = 0usize;
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let role = TensorRole::Layer { layer, role };
                let tensor = self
                    .roles
                    .get(&role)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
                let descriptor = checked_descriptor(role, tensor)?;
                source_bytes = source_bytes
                    .checked_add(descriptor.bytes)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
                plan.push(descriptor);
            }
        }
        let planned = source_bytes
            .checked_add(metadata)
            .ok_or(ResidentExpertSourceError::Geometry)?;
        let observed = memory_available()?;
        admit(planned, observed)?;
        let mut charged = metadata;
        let mut remaining = source_bytes;
        for descriptor in plan {
            // The current snapshot reflects already initialized bank pages too.
            admit(remaining, memory_available()?)?;
            let ceiling = usize::try_from(
                SOURCE_CAP
                    .checked_sub(charged as u64)
                    .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
            )
            .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
            let tensor = self.shards[0]
                .load_resident_tensor(descriptor.tensor_number, ceiling)
                .map_err(|error| match error {
                    gguf::ResidentLoadError::Allocation => ResidentExpertSourceError::Allocation,
                    gguf::ResidentLoadError::Budget => ResidentExpertSourceError::MemoryAdmission,
                    gguf::ResidentLoadError::Source(error) => {
                        ResidentExpertSourceError::Read(BindingError::Io(error))
                    }
                })?;
            charged = charged
                .checked_add(tensor.charged_bytes())
                .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
            if charged as u64 > SOURCE_CAP {
                return Err(ResidentExpertSourceError::MemoryAdmission);
            }
            remaining = remaining
                .checked_sub(descriptor.bytes)
                .ok_or(ResidentExpertSourceError::Geometry)?;
            banks.push(Bank {
                descriptor,
                tensor: tensor.into_retained(),
            });
        }
        // Bank publication itself retains the same current-source refusal.
        let last = banks.last().ok_or(ResidentExpertSourceError::Geometry)?;
        self.shards[0]
            .stream_tensor(last.descriptor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        admit(0, memory_available()?)?;
        if remaining != 0 || banks.len() != BANKS {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let report = ResidentExpertSourceReport {
            source_bytes: source_bytes as u64,
            charged_bytes: charged as u64,
            bank_count: BANKS as u32,
            source_cap_bytes: SOURCE_CAP,
            observed_mem_available_bytes: observed as u64,
            future_headroom_bytes: FUTURE_HEADROOM,
            shard0_sha256: self.shards[0].artifact_sha256(),
            copied_spans: 0,
            copied_bytes: 0,
            file_mapped: false,
        };
        self.resident_experts = Some(ResidentExpertBank {
            banks: Rc::new(banks),
            report,
            copied_spans: Cell::new(0),
            copied_bytes: Cell::new(0),
        });
        Ok(report)
    }
    pub fn resident_expert_source_report(&self) -> Option<ResidentExpertSourceReport> {
        self.resident_experts.as_ref().map(|bank| bank.report())
    }

    /// The low-RAM source (the Original's `--mmap-experts`, GGUF shards in place: generate.cpp
    /// `src.set_gguf(o.native_preset)` + `FileExpertSource::open`): the same 144 banks, but each is a read-only
    /// shared mapping of shard 0 instead of a RAM copy. Nothing is read at load; the OS file cache holds the
    /// experts that are used and can give the memory back. The bytes are the verified file's, so every consumer
    /// sees exactly what the resident copy would hold. No `MemAvailable` admission: the mapping commits no RAM.
    #[cfg(any(target_os = "linux", windows))]
    pub fn load_mapped_expert_source(
        &mut self,
    ) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        if self.topology.block_count != 48 || self.topology.expert_count != 512 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let mut banks = Vec::new();
        banks
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut source_bytes = 0usize;
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let role = TensorRole::Layer { layer, role };
                let tensor = self
                    .roles
                    .get(&role)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
                let descriptor = checked_descriptor(role, tensor)?;
                source_bytes = source_bytes
                    .checked_add(descriptor.bytes)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
                if source_bytes as u64 > SOURCE_CAP {
                    return Err(ResidentExpertSourceError::MemoryAdmission);
                }
                let mapped = self.shards[0]
                    .map_resident_tensor(descriptor.tensor_number)
                    .map_err(|error| match error {
                        gguf::ResidentLoadError::Allocation => ResidentExpertSourceError::Allocation,
                        gguf::ResidentLoadError::Budget => ResidentExpertSourceError::MemoryAdmission,
                        gguf::ResidentLoadError::Source(error) => {
                            ResidentExpertSourceError::Read(BindingError::Io(error))
                        }
                    })?;
                if mapped.len() != descriptor.bytes {
                    return Err(ResidentExpertSourceError::Geometry);
                }
                banks.push(Bank {
                    descriptor,
                    tensor: mapped.into_retained(),
                });
            }
        }
        if banks.len() != BANKS {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let report = ResidentExpertSourceReport {
            source_bytes: source_bytes as u64,
            charged_bytes: source_bytes as u64,
            bank_count: BANKS as u32,
            source_cap_bytes: SOURCE_CAP,
            observed_mem_available_bytes: 0,
            future_headroom_bytes: 0,
            shard0_sha256: self.shards[0].artifact_sha256(),
            copied_spans: 0,
            copied_bytes: 0,
            file_mapped: true,
        };
        self.resident_experts = Some(ResidentExpertBank {
            banks: Rc::new(banks),
            report,
            copied_spans: Cell::new(0),
            copied_bytes: Cell::new(0),
        });
        Ok(report)
    }
}
impl ResidentExpertBankLease {
    pub fn bank_count(&self) -> usize {
        self.banks.len()
    }
    pub fn source_bytes(&self) -> u64 {
        self.report.source_bytes
    }
    pub fn charged_source_bytes(&self) -> u64 {
        self.report.charged_bytes
    }
    /// The banks are read-only shared mappings of the verified shard (the low-RAM source): page-locking them
    /// would read and lock the whole file in RAM, so their consumers copy from pageable memory instead.
    pub fn file_mapped(&self) -> bool {
        self.report.file_mapped
    }
    pub fn retention_metadata_bytes(&self) -> usize {
        // Complete lease was minted only after this checked closed bound.
        BANKS * gguf::ResidentTensor::retention_metadata_bytes()
            + size_of::<Vec<Bank>>()
            + 2 * size_of::<usize>()
    }
}
impl ResidentExpertBankMember {
    pub fn role(&self) -> TensorRole {
        self.descriptor.role
    }
    pub fn raw_kind(&self) -> u32 {
        self.descriptor.raw_kind
    }
    pub fn tensor_number(&self) -> usize {
        self.descriptor.tensor_number
    }
    pub fn absolute_start(&self) -> u64 {
        self.descriptor.absolute_start
    }
    pub fn bytes(&self) -> &[u8] {
        self.tensor.retained_bytes()
    }
    pub fn file_mapped(&self) -> bool {
        self.tensor.file_mapped()
    }
    pub fn belongs_to_lease(&self, lease: &ResidentExpertBankLease) -> bool {
        slot(self.descriptor.role)
            .ok()
            .and_then(|n| lease.banks.get(n))
            .is_some_and(|bank| {
                bank.descriptor == self.descriptor && Rc::ptr_eq(&bank.tensor, &self.tensor)
            })
    }
}
