//! Optional raw encoded source retention, distinct from finite/device admission.
use super::*;
use std::{cell::Cell, mem::size_of, rc::Rc};
#[cfg(target_os = "linux")]
use std::{fs::File, io::Read};

const BANKS: usize = 48 * 3;
const SOURCE_CAP: u64 = 52 * 1024 * 1024 * 1024;
const FUTURE_HEADROOM: u64 = 8 * 1024 * 1024 * 1024;
// Rc headers plus the small owners, never a second encoded payload allocation.
fn retention_metadata_bytes() -> Result<usize, ResidentExpertSourceError> {
    BANKS
        .checked_mul(gguf::ResidentTensor::retention_metadata_bytes())
        .and_then(|n| n.checked_add(size_of::<Vec<Bank>>() + 2 * size_of::<usize>()))
        .ok_or(ResidentExpertSourceError::MemoryAdmission)
}

#[derive(Clone, Copy, Debug)]
pub struct ResidentExpertSourceReport {
    pub source_bytes: u64,
    pub charged_bytes: u64,
    pub bank_count: u32,
    pub source_cap_bytes: u64,
    pub observed_mem_available_bytes: u64,
    pub future_headroom_bytes: u64,
    pub shard0_sha256: [u8; 32],
    pub copied_spans: u64,
    pub copied_bytes: u64,
    /// The banks are read-only shared mappings of shard 0 (`load_mapped_expert_source`), not RAM copies.
    pub file_mapped: bool,
}
#[derive(Debug)]
pub enum ResidentExpertSourceError {
    Geometry,
    Allocation,
    MemoryAdmission,
    AlreadyEnabled,
    Read(BindingError),
}
impl fmt::Display for ResidentExpertSourceError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "resident expert source: {self:?}")
    }
}
impl Error for ResidentExpertSourceError {}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BankDescriptor {
    role: TensorRole,
    tensor_number: usize,
    raw_kind: u32,
    absolute_start: u64,
    file_size: u64,
    bytes: usize,
}
struct Bank {
    descriptor: BankDescriptor,
    tensor: Rc<gguf::ResidentTensor>,
}
pub(super) struct ResidentExpertBank {
    banks: Rc<Vec<Bank>>,
    report: ResidentExpertSourceReport,
    copied_spans: Cell<u64>,
    copied_bytes: Cell<u64>,
}

fn checked_descriptor(
    role: TensorRole,
    tensor: &ResolvedTensor,
) -> Result<BankDescriptor, ResidentExpertSourceError> {
    use LayerRole as L;
    let (columns, rows, kinds): (u64, u64, &[u32]) = match role {
        TensorRole::Layer {
            layer,
            role: L::FfnGateExperts | L::FfnUpExperts,
        } if layer < 48 => (2560, 640, &[18, 21, 22, 23]),
        TensorRole::Layer {
            layer,
            role: L::FfnDownExperts,
        } if layer < 48 => (640, 2560, &[20, 42]),
        _ => return Err(ResidentExpertSourceError::Geometry),
    };
    if tensor.shard != 0
        || tensor.dimensions != [columns, rows, 512]
        || !kinds.contains(&tensor.kind)
    {
        return Err(ResidentExpertSourceError::Geometry);
    }
    let first = plan_stream_rows(tensor, role, 0, rows, Some(0))
        .map_err(|_| ResidentExpertSourceError::Geometry)?;
    let last = plan_stream_rows(tensor, role, 0, rows, Some(511))
        .map_err(|_| ResidentExpertSourceError::Geometry)?;
    if first.0 != 0
        || first.1 == 0
        || first.1.checked_mul(512) != Some(tensor.byte_length)
        || Some(last.0) != first.1.checked_mul(511)
        || last.1 != first.1
        || last.0.checked_add(last.1) != Some(tensor.byte_length)
    {
        return Err(ResidentExpertSourceError::Geometry);
    }
    Ok(BankDescriptor {
        role,
        tensor_number: tensor.tensor_number,
        raw_kind: tensor.kind,
        absolute_start: tensor.absolute_start,
        file_size: tensor.file_size,
        bytes: usize::try_from(tensor.byte_length)
            .map_err(|_| ResidentExpertSourceError::Geometry)?,
    })
}
fn slot(role: TensorRole) -> Result<usize, BindingError> {
    let (layer, role) = match role {
        TensorRole::Layer { layer, role } if layer < 48 => (layer, role),
        _ => return Err(BindingError::Role("resident_expert_role")),
    };
    let role = match role {
        LayerRole::FfnGateExperts => 0,
        LayerRole::FfnUpExperts => 1,
        LayerRole::FfnDownExperts => 2,
        _ => return Err(BindingError::Role("resident_expert_role")),
    };
    Ok(usize::from(layer) * 3 + role)
}
// Existing resident KAR and other owners are already reflected in MemAvailable.
// This is a snapshot, never an allocation reservation or a guarantee against races.
fn memory_available() -> Result<usize, ResidentExpertSourceError> {
    #[cfg(target_os = "linux")]
    {
        let mut text = String::new();
        File::open("/proc/meminfo")
            .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?
            .take(65537)
            .read_to_string(&mut text)
            .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
        if text.len() > 65536 {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        parse_memory_available(&text)
    }
    #[cfg(windows)]
    {
        let (total, available) = leleka_libc_shim::physical_memory().ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        parse_memory_available(&format!("MemTotal: {} kB
MemAvailable: {} kB
", total / 1024, available / 1024))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Err(ResidentExpertSourceError::MemoryAdmission)
    }
}
#[cfg(any(target_os = "linux", windows, test))]
fn parse_memory_available(text: &str) -> Result<usize, ResidentExpertSourceError> {
    let mut available = None;
    let mut total = None;
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        let Some(key) = parts.next() else { continue };
        let destination = match key {
            "MemAvailable:" => &mut available,
            "MemTotal:" => &mut total,
            _ => continue,
        };
        if destination.is_some() {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        let value = parts
            .next()
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?
            .parse::<usize>()
            .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
        if parts.next() != Some("kB") || parts.next().is_some() {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        *destination = Some(
            value
                .checked_mul(1024)
                .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
        );
    }
    let available = available.ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    let total = total.ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    if total == 0 || available > total {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(available)
}
fn admit(capacity: usize, available: usize) -> Result<(), ResidentExpertSourceError> {
    if capacity as u64 > SOURCE_CAP
        || (capacity as u64)
            .checked_add(FUTURE_HEADROOM)
            .is_none_or(|n| n > available as u64)
    {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_resident_source_memory_admission(
    text: &str,
    capacity: usize,
) -> Result<(), ResidentExpertSourceError> {
    admit(capacity, parse_memory_available(text)?)
}
impl ResidentExpertBank {
    pub(super) fn note_copy(&self, bytes: usize) {
        self.copied_spans
            .set(self.copied_spans.get().saturating_add(1));
        self.copied_bytes
            .set(self.copied_bytes.get().saturating_add(bytes as u64));
    }
    fn report(&self) -> ResidentExpertSourceReport {
        ResidentExpertSourceReport {
            copied_spans: self.copied_spans.get(),
            copied_bytes: self.copied_bytes.get(),
            ..self.report
        }
    }
    pub(super) fn tensor(
        &self,
        role: TensorRole,
        tensor: &ResolvedTensor,
    ) -> Result<&gguf::ResidentTensor, BindingError> {
        let descriptor = checked_descriptor(role, tensor)
            .map_err(|_| BindingError::Geometry("resident_expert_descriptor"))?;
        let bank = self
            .banks
            .get(slot(role)?)
            .ok_or(BindingError::Geometry("resident_expert_directory"))?;
        if bank.descriptor != descriptor || bank.tensor.len() != descriptor.bytes {
            return Err(BindingError::Geometry("resident_expert_descriptor"));
        }
        Ok(&bank.tensor)
    }
}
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

#[path = "qwen4exp_digest_capture.rs"]
mod digest_capture;
pub use digest_capture::ProvisionalExpertSource;

/// Complete admitted catalog retention. This owns existing storage only:
/// no current-row, finite, registration, alias or completion authority.
pub struct ResidentExpertBankLease {
    banks: Rc<Vec<Bank>>,
    report: ResidentExpertSourceReport,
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
/// Exact named bank retained from an admitted catalog, not caller bytes/ranges.
/// `bytes` is initialized immutable addressability, never a finite/pinned proof.
#[derive(Clone)]
pub struct ResidentExpertBankMember {
    descriptor: BankDescriptor,
    tensor: Rc<gguf::ResidentTensor>,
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
impl Qwen4ExpArtifact {
    /// Short actual artifact borrow; result owns all144 existing allocations.
    pub fn resident_expert_bank_lease(&self) -> Result<ResidentExpertBankLease, BindingError> {
        let bank = self
            .resident_experts
            .as_ref()
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if bank.banks.len() != BANKS
            || bank.report.bank_count != BANKS as u32
            || bank.report.charged_bytes > SOURCE_CAP
        {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        for (number, member) in bank.banks.iter().enumerate() {
            let tensor = self
                .roles
                .get(&member.descriptor.role)
                .ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
            if slot(member.descriptor.role)? != number {
                return Err(BindingError::Geometry("resident_expert_directory"));
            }
            bank.tensor(member.descriptor.role, tensor)?;
            self.shards[0]
                .validate_retained_tensor(&member.tensor)
                .map_err(BindingError::Io)?;
        }
        Ok(ResidentExpertBankLease {
            banks: Rc::clone(&bank.banks),
            report: bank.report(),
        })
    }
    /// Rechecks real catalog membership/current sameFD before releasing borrow.
    pub fn resident_expert_bank_member(
        &self,
        lease: &ResidentExpertBankLease,
        layer: u8,
        role: LayerRole,
    ) -> Result<ResidentExpertBankMember, BindingError> {
        let bank = self
            .resident_experts
            .as_ref()
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if !Rc::ptr_eq(&bank.banks, &lease.banks) || lease.banks.len() != BANKS {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        let role = TensorRole::Layer { layer, role };
        let number = slot(role)?;
        let resolved = self
            .roles
            .get(&role)
            .ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
        bank.tensor(role, resolved)?;
        let member = &lease.banks[number];
        self.shards[0]
            .validate_retained_tensor(&member.tensor)
            .map_err(BindingError::Io)?;
        Ok(ResidentExpertBankMember {
            descriptor: member.descriptor,
            tensor: Rc::clone(&member.tensor),
        })
    }
}

/// Immutable initialized fixed-expert addressability, not source health,
/// registration, finite data or a runtime row/Context certificate.
#[derive(Clone)]
pub struct ResidentExpertBankSpan {
    member: ResidentExpertBankMember,
    expert: u32,
    offset: usize,
    length: usize,
}
impl ResidentExpertBankSpan {
    pub fn bytes(&self) -> &[u8] {
        &self.member.bytes()[self.offset..self.offset + self.length]
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn expert(&self) -> u32 {
        self.expert
    }
    pub fn role(&self) -> TensorRole {
        self.member.role()
    }
    pub fn raw_kind(&self) -> u32 {
        self.member.raw_kind()
    }
    /// The bytes are a read-only shared mapping of the verified shard (the low-RAM source), so a read
    /// may fault the page in from the file.
    pub fn file_mapped(&self) -> bool {
        self.member.file_mapped()
    }
    pub fn belongs_to(&self, member: &ResidentExpertBankMember) -> bool {
        self.member.descriptor == member.descriptor
            && Rc::ptr_eq(&self.member.tensor, &member.tensor)
    }
}
impl ResidentExpertBank {
    pub(super) fn span(
        &self,
        role: TensorRole,
        tensor: &ResolvedTensor,
        expert: u32,
    ) -> Result<ResidentExpertBankSpan, BindingError> {
        if expert >= 512 {
            return Err(BindingError::Range("resident_expert"));
        }
        self.tensor(role, tensor)?;
        let rows = if matches!(
            role,
            TensorRole::Layer {
                role: LayerRole::FfnDownExperts,
                ..
            }
        ) {
            2560
        } else {
            640
        };
        let (offset, length) = plan_stream_rows(tensor, role, 0, rows, Some(u64::from(expert)))?;
        let offset = usize::try_from(offset).map_err(|_| BindingError::Range("resident_expert"))?;
        let length = usize::try_from(length).map_err(|_| BindingError::Range("resident_expert"))?;
        let bank = &self.banks[slot(role)?];
        if offset
            .checked_add(length)
            .is_none_or(|end| end > bank.tensor.retained_bytes().len())
        {
            return Err(BindingError::Range("resident_expert"));
        }
        Ok(ResidentExpertBankSpan {
            member: ResidentExpertBankMember {
                descriptor: bank.descriptor,
                tensor: Rc::clone(&bank.tensor),
            },
            expert,
            offset,
            length,
        })
    }
}
