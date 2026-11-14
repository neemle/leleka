//! Methods of `Qwen4ExpArtifact`: `load_resident_expert_source`, `check_expert_layout`, `plan_banks`, `load_banks` a...
//! Methods of `ResidentExpertBankLease`: `bank_count`, `source_bytes`, `charged_source_bytes`, `file_mapped` and 1 m...

use super::{
    BANKS, BTreeMap, BTreeSet, Bank, BankDescriptor, BindingError, Cell, Error, FUTURE_HEADROOM, Qwen4ExpArtifact, Rc,
    ResidentExpertBank, ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertSourceError,
    ResidentExpertSourceReport, SOURCE_CAP, TensorRole, admit, checked_descriptor, expert_roles, gguf,
    retention_metadata_bytes, size_of, slot, topology,
};
#[cfg(any(target_os="linux", windows, not(any(target_os="linux",windows))))]
use super::memory_available;
#[cfg(target_os="linux")]
use super::{File, Read};

/// The memory the admission saw: `MemAvailable` bytes observed and the headroom kept for the future.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemoryReading {
    observed: usize,
    headroom: u64,
}

impl Qwen4ExpArtifact {
    /// Explicit fresh-owner load; called before publishing a selected binding.
    /// No tensor finite admission is performed on unused expert banks.
    pub fn load_resident_expert_source(&mut self) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        self.check_expert_layout()?;
        let mut plan = Vec::new();
        plan.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut banks = Vec::new();
        banks.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let metadata = resident_metadata_bytes(plan.capacity(), banks.capacity())?;
        let source_bytes = self.plan_banks(&mut plan)?;
        let observed = admit_plan(source_bytes, metadata)?;
        let (charged, remaining) = self.load_banks(plan, &mut banks, metadata, source_bytes)?;
        self.verify_loaded_banks(&banks, remaining)?;
        let report =
            self.bank_report(source_bytes, charged, MemoryReading { observed, headroom: FUTURE_HEADROOM }, false);
        Ok(self.publish_banks(banks, report))
    }

    /// The model is not already enabled and has the closed expert layout.
    fn check_expert_layout(&self) -> Result<(), ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        if self.topology.block_count != 48 || self.topology.expert_count != 512 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(())
    }

    /// The descriptor of every expert tensor, in bank order, pushed on `plan`; returns their total bytes.
    fn plan_banks(&self, plan: &mut Vec<BankDescriptor>) -> Result<usize, ResidentExpertSourceError> {
        let mut source_bytes = 0usize;
        for role in expert_roles() {
            let tensor = self.roles.get(&role).ok_or(ResidentExpertSourceError::Geometry)?;
            let descriptor = checked_descriptor(role, tensor)?;
            source_bytes = source_bytes.checked_add(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
            plan.push(descriptor);
        }
        Ok(source_bytes)
    }

    /// Reads every planned tensor into a resident bank under the memory admission; returns (charged, remaining) bytes.
    fn load_banks(
        &mut self,
        plan: Vec<BankDescriptor>,
        banks: &mut Vec<Bank>,
        metadata: usize,
        source_bytes: usize,
    ) -> Result<(usize, usize), ResidentExpertSourceError> {
        let mut charged = metadata;
        let mut remaining = source_bytes;
        for descriptor in plan {
            // The current snapshot reflects already initialized bank pages too.
            admit(remaining, memory_available()?)?;
            let ceiling = usize::try_from(
                SOURCE_CAP.checked_sub(charged as u64).ok_or(ResidentExpertSourceError::MemoryAdmission)?,
            )
            .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
            let tensor = self.shards[0]
                .load_resident_tensor(descriptor.tensor_number, ceiling)
                .map_err(load_error_to_source_error)?;
            charged = charged.checked_add(tensor.charged_bytes()).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
            if charged as u64 > SOURCE_CAP {
                return Err(ResidentExpertSourceError::MemoryAdmission);
            }
            remaining = remaining.checked_sub(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
            banks.push(Bank { descriptor, tensor: tensor.into_retained() });
        }
        Ok((charged, remaining))
    }

    /// Bank publication itself retains the same current-source refusal.
    fn verify_loaded_banks(&mut self, banks: &[Bank], remaining: usize) -> Result<(), ResidentExpertSourceError> {
        let last = banks.last().ok_or(ResidentExpertSourceError::Geometry)?;
        self.shards[0]
            .stream_tensor(last.descriptor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        admit(0, memory_available()?)?;
        if remaining != 0 || banks.len() != BANKS {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(())
    }

    fn bank_report(
        &self,
        source_bytes: usize,
        charged: usize,
        memory: MemoryReading,
        file_mapped: bool,
    ) -> ResidentExpertSourceReport {
        let MemoryReading { observed, headroom } = memory;
        ResidentExpertSourceReport {
            source_bytes: source_bytes as u64,
            charged_bytes: charged as u64,
            bank_count: BANKS as u32,
            source_cap_bytes: SOURCE_CAP,
            observed_mem_available_bytes: observed as u64,
            future_headroom_bytes: headroom,
            shard0_sha256: self.shards[0].artifact_sha256(),
            copied_spans: 0,
            copied_bytes: 0,
            file_mapped,
        }
    }

    fn publish_banks(&mut self, banks: Vec<Bank>, report: ResidentExpertSourceReport) -> ResidentExpertSourceReport {
        self.resident_experts = Some(ResidentExpertBank {
            banks: Rc::new(banks),
            report,
            copied_spans: Cell::new(0),
            copied_bytes: Cell::new(0),
        });
        report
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
    pub fn load_mapped_expert_source(&mut self) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        self.check_expert_layout()?;
        let mut banks = Vec::new();
        banks.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut source_bytes = 0usize;
        for role in expert_roles() {
            let tensor = self.roles.get(&role).ok_or(ResidentExpertSourceError::Geometry)?;
            let descriptor = checked_descriptor(role, tensor)?;
            source_bytes = source_bytes.checked_add(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
            if source_bytes as u64 > SOURCE_CAP {
                return Err(ResidentExpertSourceError::MemoryAdmission);
            }
            banks.push(self.map_bank(descriptor)?);
        }
        if banks.len() != BANKS {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let report = self.bank_report(source_bytes, source_bytes, MemoryReading { observed: 0, headroom: 0 }, true);
        Ok(self.publish_banks(banks, report))
    }

    /// One bank as a read-only mapping of the tensor in shard 0.
    #[cfg(any(target_os = "linux", windows))]
    fn map_bank(&mut self, descriptor: BankDescriptor) -> Result<Bank, ResidentExpertSourceError> {
        let mapped =
            self.shards[0].map_resident_tensor(descriptor.tensor_number).map_err(load_error_to_source_error)?;
        if mapped.len() != descriptor.bytes {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(Bank { descriptor, tensor: mapped.into_retained() })
    }
}

fn load_error_to_source_error(error: gguf::ResidentLoadError) -> ResidentExpertSourceError {
    match error {
        gguf::ResidentLoadError::Allocation => ResidentExpertSourceError::Allocation,
        gguf::ResidentLoadError::Budget => ResidentExpertSourceError::MemoryAdmission,
        gguf::ResidentLoadError::Source(error) => ResidentExpertSourceError::Read(BindingError::Io(error)),
    }
}

/// The bytes of the plan, bank and retention tables (of the given capacities), charged before anything is read.
fn resident_metadata_bytes(plan_capacity: usize, banks_capacity: usize) -> Result<usize, ResidentExpertSourceError> {
    plan_capacity
        .checked_mul(size_of::<BankDescriptor>())
        .and_then(|v| v.checked_add(banks_capacity.checked_mul(size_of::<Bank>())?))
        .and_then(|v| v.checked_add(size_of::<ResidentExpertBank>() + 2 * size_of::<usize>()))
        .and_then(|v| v.checked_add(retention_metadata_bytes().ok()?))
        .ok_or(ResidentExpertSourceError::Geometry)
}

/// The memory admission of the whole plan; returns the observed available memory.
fn admit_plan(source_bytes: usize, metadata: usize) -> Result<usize, ResidentExpertSourceError> {
    let planned = source_bytes.checked_add(metadata).ok_or(ResidentExpertSourceError::Geometry)?;
    let observed = memory_available()?;
    admit(planned, observed)?;
    Ok(observed)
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
        BANKS * gguf::ResidentTensor::retention_metadata_bytes() + size_of::<Vec<Bank>>() + 2 * size_of::<usize>()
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
            .is_some_and(|bank| bank.descriptor == self.descriptor && Rc::ptr_eq(&bank.tensor, &self.tensor))
    }
}
