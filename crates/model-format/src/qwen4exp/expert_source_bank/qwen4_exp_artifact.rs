//! Loading the resident expert source onto Qwen4ExpArtifact: layout check, bank plan, memory-admitted reads of the
//! expert banks (three per trunk layer), report and publish, plus the low-RAM variant mapping them from shard 0.

use super::super::compiled_shapes;
use super::{
    Bank, BankDescriptor, BindingError, Cell, FUTURE_HEADROOM, Qwen4ExpArtifact, Rc, ResidentExpertBank,
    ResidentExpertBankLease, ResidentExpertBankMember, ResidentExpertSourceError, ResidentExpertSourceReport,
    SOURCE_CAP, TensorRole, admit, checked_descriptor, expert_roles, gguf, memory_available, retention_metadata_bytes,
    size_of, slot,
};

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
        let layers = self.expert_layers()?;
        let count = usize::from(layers) * 3;
        let mut plan = Vec::new();
        plan.try_reserve_exact(count).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut banks = Vec::new();
        banks.try_reserve_exact(count).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let metadata = resident_metadata_bytes(plan.capacity(), banks.capacity(), count)?;
        let source_bytes = self.plan_banks(layers, &mut plan)?;
        let observed = admit_plan(source_bytes, metadata)?;
        let (charged, remaining) = self.load_banks(plan, &mut banks, metadata, source_bytes)?;
        self.verify_loaded_banks(&banks, count, remaining)?;
        let memory = MemoryReading { observed, headroom: FUTURE_HEADROOM };
        let report = self.bank_report(&banks, (source_bytes, charged), memory, false);
        Ok(self.publish_banks(banks, report))
    }

    /// The trunk layers that have routed experts, for a model not already enabled whose layout a compiled set has.
    fn expert_layers(&self) -> Result<u8, ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        let topology = &self.topology;
        let (blocks, experts) = (topology.block_count, topology.expert_count);
        compiled_shapes::expert_layers(blocks, experts, topology.embedding_length)
            .ok_or(ResidentExpertSourceError::Geometry)
    }

    /// The descriptor of every expert tensor, in bank order, pushed on `plan`; returns their total bytes.
    fn plan_banks(&self, layers: u8, plan: &mut Vec<BankDescriptor>) -> Result<usize, ResidentExpertSourceError> {
        let mut source_bytes = 0usize;
        for role in expert_roles(layers) {
            let tensor = self.roles.get(&role).ok_or(ResidentExpertSourceError::Geometry)?;
            let descriptor = checked_descriptor(role, tensor)?;
            source_bytes = source_bytes.checked_add(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
            plan.push(descriptor);
        }
        Ok(source_bytes)
    }

    /// Reads every planned tensor into a resident bank under the memory admission; returns (charged, remaining) bytes.
    /// A bank keeps its bytes where they stay: a run of neighbouring expert tensors is one large parallel read
    /// placed straight into the banks, never a buffer the size of the file copied out afterwards.
    fn load_banks(
        &mut self,
        plan: Vec<BankDescriptor>,
        banks: &mut Vec<Bank>,
        metadata: usize,
        source_bytes: usize,
    ) -> Result<(usize, usize), ResidentExpertSourceError> {
        // `LELEKA_LOAD_READ=legacy` keeps the tensor-by-tensor read; so does a source whose tensors are files of
        // their own, where one descriptor does not reach every byte.
        if crate::settings::legacy_sequential_read() || self.expert_file().has_external_tensors() {
            return self.load_banks_one_by_one(plan, banks, metadata, source_bytes);
        }
        self.load_banks_in_runs(plan, banks, metadata, source_bytes)
    }

    /// The read that came before this item, kept whole behind the legacy setting: one tensor at a time.
    fn load_banks_one_by_one(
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
            let ceiling = bank_ceiling(charged)?;
            let tensor = self
                .expert_file_mut()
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

    /// The largest runs of neighbouring expert tensors the memory still admits, each read once and placed as it
    /// arrives. Where the whole does not fit, the largest piece that does is read first and the layout is finished
    /// by the next run, never by reading the tensors one at a time.
    fn load_banks_in_runs(
        &mut self,
        plan: Vec<BankDescriptor>,
        banks: &mut Vec<Bank>,
        metadata: usize,
        source_bytes: usize,
    ) -> Result<(usize, usize), ResidentExpertSourceError> {
        let numbers: Vec<usize> = plan.iter().map(|descriptor| descriptor.tensor_number).collect();
        let mut charged = metadata;
        let mut remaining = source_bytes;
        let mut from = 0usize;
        while from < numbers.len() {
            // The current snapshot reflects already initialized bank pages too.
            admit(remaining, memory_available()?)?;
            let ceiling = bank_ceiling(charged)?;
            let loaded = self
                .expert_file_mut()
                .load_resident_run(&numbers, &mut from, ceiling)
                .map_err(load_error_to_source_error)?;
            let first = from.checked_sub(loaded.len()).ok_or(ResidentExpertSourceError::Geometry)?;
            (charged, remaining) = file_run(&plan[first..from], loaded, banks, charged, remaining)?;
        }
        Ok((charged, remaining))
    }

    /// Bank publication itself retains the same current-source refusal.
    fn verify_loaded_banks(
        &mut self,
        banks: &[Bank],
        count: usize,
        remaining: usize,
    ) -> Result<(), ResidentExpertSourceError> {
        let last = banks.last().ok_or(ResidentExpertSourceError::Geometry)?;
        self.expert_file_mut()
            .stream_tensor(last.descriptor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        admit(0, memory_available()?)?;
        if remaining != 0 || banks.len() != count {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(())
    }

    fn bank_report(
        &self,
        banks: &[Bank],
        charged: (usize, usize),
        memory: MemoryReading,
        file_mapped: bool,
    ) -> ResidentExpertSourceReport {
        let MemoryReading { observed, headroom } = memory;
        ResidentExpertSourceReport {
            source_bytes: charged.0 as u64,
            charged_bytes: charged.1 as u64,
            bank_count: banks.len() as u32,
            source_cap_bytes: SOURCE_CAP,
            observed_mem_available_bytes: observed as u64,
            future_headroom_bytes: headroom,
            shard0_sha256: self.expert_file().artifact_sha256(),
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
    /// `src.set_gguf(o.native_preset)` + `FileExpertSource::open`): the same banks, but each is a read-only
    /// shared mapping of shard 0 instead of a RAM copy. Nothing is read at load; the OS file cache holds the
    /// experts that are used and can give the memory back. The bytes are the verified file's, so every consumer
    /// sees exactly what the resident copy would hold. No `MemAvailable` admission: the mapping commits no RAM.
    #[cfg(any(target_os = "linux", windows))]
    pub fn load_mapped_expert_source(&mut self) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        let layers = self.expert_layers()?;
        let count = usize::from(layers) * 3;
        let mut banks = Vec::new();
        banks.try_reserve_exact(count).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut source_bytes = 0usize;
        for role in expert_roles(layers) {
            let tensor = self.roles.get(&role).ok_or(ResidentExpertSourceError::Geometry)?;
            let descriptor = checked_descriptor(role, tensor)?;
            source_bytes = source_bytes.checked_add(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
            if source_bytes as u64 > SOURCE_CAP {
                return Err(ResidentExpertSourceError::MemoryAdmission);
            }
            banks.push(self.map_bank(descriptor)?);
        }
        if banks.len() != count {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let memory = MemoryReading { observed: 0, headroom: 0 };
        let report = self.bank_report(&banks, (source_bytes, source_bytes), memory, true);
        Ok(self.publish_banks(banks, report))
    }

    /// One bank as a read-only mapping of the tensor in shard 0.
    #[cfg(any(target_os = "linux", windows))]
    fn map_bank(&mut self, descriptor: BankDescriptor) -> Result<Bank, ResidentExpertSourceError> {
        let mapped =
            self.expert_file_mut().map_resident_tensor(descriptor.tensor_number).map_err(load_error_to_source_error)?;
        if mapped.len() != descriptor.bytes {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(Bank { descriptor, tensor: mapped.into_retained() })
    }
}

/// Files the tensors a run places as banks, charging each against the same admission the tensor-by-tensor read
/// charges; returns the bytes charged and the bytes still to read once this run is filed.
/// A tensor is filed against the descriptor it was read from: a run whose tensors are not the descriptors it was
/// planned from is refused whole, and no bank is filed with another tensor's bytes.
fn file_run(
    descriptors: &[BankDescriptor],
    loaded: Vec<gguf::ResidentTensor>,
    banks: &mut Vec<Bank>,
    mut charged: usize,
    mut remaining: usize,
) -> Result<(usize, usize), ResidentExpertSourceError> {
    if descriptors.len() != loaded.len()
        || !descriptors
            .iter()
            .zip(loaded.iter())
            .all(|(descriptor, tensor)| descriptor.tensor_number == tensor.tensor_number())
    {
        return Err(ResidentExpertSourceError::Geometry);
    }
    for (descriptor, tensor) in descriptors.iter().zip(loaded) {
        charged = charged.checked_add(tensor.charged_bytes()).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        if charged as u64 > SOURCE_CAP {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        remaining = remaining.checked_sub(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
        banks.push(Bank { descriptor: *descriptor, tensor: tensor.into_retained() });
    }
    Ok((charged, remaining))
}

/// The bytes still admissible under the source cap once `charged` bytes of bank are held.
fn bank_ceiling(charged: usize) -> Result<usize, ResidentExpertSourceError> {
    usize::try_from(SOURCE_CAP.checked_sub(charged as u64).ok_or(ResidentExpertSourceError::MemoryAdmission)?)
        .map_err(|_| ResidentExpertSourceError::MemoryAdmission)
}

fn load_error_to_source_error(error: gguf::ResidentLoadError) -> ResidentExpertSourceError {
    match error {
        gguf::ResidentLoadError::Allocation => ResidentExpertSourceError::Allocation,
        gguf::ResidentLoadError::Budget => ResidentExpertSourceError::MemoryAdmission,
        gguf::ResidentLoadError::Source(error) => ResidentExpertSourceError::Read(BindingError::Io(error)),
    }
}

/// The bytes of the plan, bank and retention tables (of the given capacities), charged before anything is read.
fn resident_metadata_bytes(
    plan_capacity: usize,
    banks_capacity: usize,
    count: usize,
) -> Result<usize, ResidentExpertSourceError> {
    plan_capacity
        .checked_mul(size_of::<BankDescriptor>())
        .and_then(|v| v.checked_add(banks_capacity.checked_mul(size_of::<Bank>())?))
        .and_then(|v| v.checked_add(size_of::<ResidentExpertBank>() + 2 * size_of::<usize>()))
        .and_then(|v| v.checked_add(retention_metadata_bytes(count).ok()?))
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
    /// Trunk layers that have routed experts: three banks each.
    pub fn layers(&self) -> usize {
        self.banks.len() / 3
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
        self.banks.len() * gguf::ResidentTensor::retention_metadata_bytes()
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
    /// Routed experts of the bank: its bytes are this many equal spans.
    pub fn experts(&self) -> usize {
        self.descriptor.experts as usize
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

#[cfg(test)]
mod run_pairing_tests {
    use super::*;
    use crate::qwen4exp::LayerRole;
    use sha2::{Digest, Sha256};

    /// A GGUF of two small tensors, tiled with the data-section alignment, each a pattern of its own.
    struct TwoBanks {
        path: std::path::PathBuf,
        bytes: Vec<u8>,
        sizes: [usize; 2],
    }

    impl TwoBanks {
        fn write() -> TwoBanks {
            let sizes = [64usize, 96];
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path = std::env::temp_dir().join(format!("leleka-file-run-{}-{nonce}.gguf", std::process::id()));
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend((sizes.len() as u64).to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            let mut fields = Vec::new();
            for (number, &size) in sizes.iter().enumerate() {
                let name = format!("bank.{number}");
                bytes.extend((name.len() as u64).to_le_bytes());
                bytes.extend(name.bytes());
                bytes.extend(1u32.to_le_bytes());
                bytes.extend((size as u64).to_le_bytes());
                bytes.extend(24u32.to_le_bytes());
                fields.push(bytes.len());
                bytes.extend(0u64.to_le_bytes());
            }
            let mut place = 0u64;
            for (at, &size) in sizes.iter().enumerate() {
                bytes[fields[at]..fields[at] + 8].copy_from_slice(&place.to_le_bytes());
                place = (place + size as u64).div_ceil(32) * 32;
            }
            bytes.resize((fields[1] + 8).div_ceil(32) * 32, 0);
            for (number, &size) in sizes.iter().enumerate() {
                let tensor: Vec<u8> = (0..size).map(|at| ((at % 251) as u8).wrapping_add((number * 7) as u8)).collect();
                bytes.extend_from_slice(&tensor);
                bytes.resize(bytes.len().div_ceil(32) * 32, 0);
            }
            std::fs::write(&path, &bytes).unwrap();
            TwoBanks { path, bytes, sizes }
        }

        fn open(&self) -> gguf::VerifiedGgufFile {
            let hex = Sha256::digest(&self.bytes).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            gguf::VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
        }

        /// The descriptor of tensor `number`, as the bank plan holds it.
        fn descriptor(&self, number: usize) -> BankDescriptor {
            BankDescriptor {
                role: TensorRole::Layer { layer: 0, role: LayerRole::FfnGateInp },
                tensor_number: number,
                raw_kind: 24,
                experts: 1,
                absolute_start: 0,
                file_size: self.bytes.len() as u64,
                bytes: self.sizes[number],
            }
        }
    }

    impl Drop for TwoBanks {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// A run is filed against the descriptors it was planned from. Filed against the other pair it is refused
    /// whole, and no bank is filed with another tensor's bytes.
    #[test]
    fn a_run_filed_against_descriptors_it_was_not_read_from_is_refused() {
        let file = TwoBanks::write();
        let descriptors = [file.descriptor(0), file.descriptor(1)];
        let total = file.sizes.iter().sum();
        let mut source = file.open();
        let loaded = vec![
            source.load_resident_tensor(0, usize::MAX).unwrap(),
            source.load_resident_tensor(1, usize::MAX).unwrap(),
        ];
        let mut banks = Vec::new();
        let (charged, remaining) = file_run(&descriptors, loaded, &mut banks, 0, total).unwrap();
        assert_eq!(banks.len(), 2, "the descriptors that match the run file both banks");
        assert_eq!(charged, 64 + 96, "each bank is charged for what it keeps");
        assert_eq!(remaining, 0);
        let mut source = file.open();
        let loaded = vec![
            source.load_resident_tensor(0, usize::MAX).unwrap(),
            source.load_resident_tensor(1, usize::MAX).unwrap(),
        ];
        let mut banks = Vec::new();
        let swapped = [descriptors[1], descriptors[0]];
        let refused = file_run(&swapped, loaded, &mut banks, 0, total);
        assert!(matches!(refused, Err(ResidentExpertSourceError::Geometry)), "a shifted pairing is refused");
        assert!(banks.is_empty(), "a refused run files no bank");
    }
}
