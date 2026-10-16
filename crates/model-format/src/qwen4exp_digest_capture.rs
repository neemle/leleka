//! Provisional transport: deliberately no byte accessor, source certificate,
//! Clone, or model view. Only the genuine model's bank boundary consumes it.
use super::*;
use std::{fs::File, path::Path};

const RETAINED_KAR_BYTES: u64 = 55_295_529_472;
const FUTURE_MTP_BYTES: usize = 823_889_723;
const FUTURE_PROFILE_BYTES: usize = 196_632;
const FUTURE_METADATA_BYTES: usize = 16 * 1024 * 1024;
const FUTURE_OWNERS: usize = FUTURE_MTP_BYTES + FUTURE_PROFILE_BYTES + FUTURE_METADATA_BYTES;

struct CapturedTensor {
    descriptor: BankDescriptor,
    bytes: Box<[u8]>,
    charged_bytes: usize,
    covered: usize,
}

/// No bytes are available through this type. Drop discards provisional owners.
/// Adoption must be called at the existing bank boundary, AFTER the caller's
/// unchanged KAR/provenance/MTP/profile gates; it does not certify those gates.
pub struct ProvisionalExpertSource {
    cells: Vec<CapturedTensor>,
    banks: Vec<Bank>,
    error: Option<ResidentExpertSourceError>,
    source: Option<u64>,
    charged: usize,
    source_bytes: usize,
    observed: usize,
    incremental: Option<IncrementalCapture>,
}

fn capture_admit(
    capacity: usize,
    future: usize,
    available: usize,
) -> Result<(), ResidentExpertSourceError> {
    let headroom =
        usize::try_from(FUTURE_HEADROOM).map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
    if capacity as u64 > SOURCE_CAP
        || capacity
            .checked_add(future)
            .and_then(|n| n.checked_add(headroom))
            .is_none_or(|n| n > available)
    {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(())
}

fn provisional_descriptor(
    index: &TensorIndex,
    role: TensorRole,
) -> Result<BankDescriptor, ResidentExpertSourceError> {
    let TensorRole::Layer {
        layer,
        role: layer_role,
    } = role
    else {
        return Err(ResidentExpertSourceError::Geometry);
    };
    let suffix = match layer_role {
        LayerRole::FfnGateExperts => "ffn_gate_exps.weight",
        LayerRole::FfnUpExperts => "ffn_up_exps.weight",
        LayerRole::FfnDownExperts => "ffn_down_exps.weight",
        _ => return Err(ResidentExpertSourceError::Geometry),
    };
    let name = format!("blk.{layer}.{suffix}");
    let (tensor_number, tensor) = index
        .tensors
        .iter()
        .enumerate()
        .find(|(_, tensor)| tensor.name == name)
        .ok_or(ResidentExpertSourceError::Geometry)?;
    let absolute_start = index
        .summary
        .data_start
        .checked_add(tensor.offset)
        .ok_or(ResidentExpertSourceError::Geometry)?;
    let resolved = ResolvedTensor {
        shard: 0,
        tensor_number,
        name,
        kind: tensor.kind,
        dimensions: tensor.dimensions.clone(),
        absolute_start,
        byte_length: tensor.bytes,
        file_size: index.summary.file_size,
    };
    let descriptor = checked_descriptor(role, &resolved)?;
    if absolute_start
        .checked_add(descriptor.bytes as u64)
        .is_none_or(|n| n > descriptor.file_size)
    {
        return Err(ResidentExpertSourceError::Geometry);
    }
    Ok(descriptor)
}

impl ProvisionalExpertSource {
    fn empty() -> Self {
        Self {
            cells: Vec::new(),
            banks: Vec::new(),
            error: None,
            source: None,
            charged: 0,
            source_bytes: 0,
            observed: 0,
            incremental: None,
        }
    }
    fn fail(&mut self, error: ResidentExpertSourceError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
        self.cells.clear();
        self.banks.clear();
        self.source = None;
        self.incremental = None;
    }
    pub(crate) fn geometry_failure() -> Self {
        let mut capture = Self::empty();
        capture.fail(ResidentExpertSourceError::Geometry);
        capture
    }
    pub(crate) fn prepare(index: &TensorIndex, retained_kar: Option<&File>) -> Self {
        let mut capture = Self::empty();
        if let Err(error) = capture.prepare_inner(index, retained_kar) {
            capture.fail(error);
        }
        capture
    }
    fn prepare_inner(
        &mut self,
        index: &TensorIndex,
        retained_kar: Option<&File>,
    ) -> Result<(), ResidentExpertSourceError> {
        // Observation ONLY: seals/SHA/CRC stay at the original later KAR gate.
        // The keeper's already retained memfd pages are in MemAvailable, so its
        // 55 GiB is not also charged as a future allocation.
        let observed_kar = retained_kar
            .and_then(|file| file.metadata().ok())
            .filter(|metadata| metadata.is_file() && metadata.len() == RETAINED_KAR_BYTES)
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        let _ = observed_kar;
        if index.summary.file_size != PINNED_IDENTITIES[0].0 || index.tensors.len() != 1223 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        self.cells
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.banks
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.charged = self
            .cells
            .capacity()
            .checked_mul(size_of::<CapturedTensor>())
            .and_then(|n| n.checked_add(self.banks.capacity().checked_mul(size_of::<Bank>())?))
            .and_then(|n| n.checked_add(size_of::<Self>() + size_of::<ResidentExpertBank>()))
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        // First geometry pass prevents allocation before complete closed layout.
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let descriptor = provisional_descriptor(index, TensorRole::Layer { layer, role })?;
                self.source_bytes = self
                    .source_bytes
                    .checked_add(descriptor.bytes)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
            }
        }
        let planned = self
            .charged
            .checked_add(self.source_bytes)
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        self.observed = memory_available()?;
        capture_admit(planned, FUTURE_OWNERS, self.observed)?;
        let mut remaining = self.source_bytes;
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let descriptor = provisional_descriptor(index, TensorRole::Layer { layer, role })?;
                for previous in &self.cells {
                    let left = previous.descriptor.absolute_start;
                    let right = left + previous.descriptor.bytes as u64;
                    let start = descriptor.absolute_start;
                    let end = start + descriptor.bytes as u64;
                    if left < end && start < right {
                        return Err(ResidentExpertSourceError::Geometry);
                    }
                }
                capture_admit(remaining, FUTURE_OWNERS, memory_available()?)?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(descriptor.bytes)
                    .map_err(|_| ResidentExpertSourceError::Allocation)?;
                let charged_bytes = bytes.capacity();
                self.charged = self
                    .charged
                    .checked_add(charged_bytes)
                    .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
                if self.charged as u64 > SOURCE_CAP {
                    return Err(ResidentExpertSourceError::MemoryAdmission);
                }
                capture_admit(
                    remaining
                        .checked_sub(descriptor.bytes)
                        .and_then(|n| n.checked_add(charged_bytes))
                        .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
                    FUTURE_OWNERS,
                    memory_available()?,
                )?;
                bytes.resize(descriptor.bytes, 0);
                self.cells.push(CapturedTensor {
                    descriptor,
                    bytes: bytes.into_boxed_slice(),
                    charged_bytes,
                    covered: 0,
                });
                remaining -= descriptor.bytes;
            }
        }
        capture_admit(0, FUTURE_OWNERS, memory_available()?)?;
        Ok(())
    }
    pub(crate) fn observe(&mut self, position: u64, chunk: &[u8]) {
        if let Some(incremental) = &mut self.incremental {
            #[cfg(test)]
            let available = incremental.test_available;
            let result = incremental.observe_inner(position, chunk, || {
                #[cfg(test)]
                if let Some(available) = available {
                    return Ok(available);
                }
                memory_available()
            });
            if let Err(error) = result {
                self.fail(error);
            }
            return;
        }
        if self.error.is_some() {
            return;
        }
        let Some(end) = position.checked_add(chunk.len() as u64) else {
            self.fail(ResidentExpertSourceError::Geometry);
            return;
        };
        for cell in &mut self.cells {
            let start = cell.descriptor.absolute_start;
            let bank_end = start + cell.descriptor.bytes as u64;
            let left = start.max(position);
            let right = bank_end.min(end);
            if left >= right {
                continue;
            }
            let offset = (left - start) as usize;
            let count = (right - left) as usize;
            if offset != cell.covered {
                self.fail(ResidentExpertSourceError::Geometry);
                return;
            }
            let source = (left - position) as usize;
            cell.bytes[offset..offset + count].copy_from_slice(&chunk[source..source + count]);
            cell.covered += count;
        }
    }
    pub(crate) fn bind_verified(&mut self, source: &mut VerifiedGgufFile) {
        if self.error.is_none()
            && self.incremental.is_some()
            && let Err(error) = self.finish_incremental(source)
        {
            self.fail(error);
        }
        if self.error.is_some() {
            return;
        }
        let checked = (|| {
            for cell in &self.cells {
                if cell.covered != cell.bytes.len()
                    || provisional_descriptor(source.index(), cell.descriptor.role)?
                        != cell.descriptor
                {
                    return Err(ResidentExpertSourceError::Geometry);
                }
            }
            source
                .capture_source_identity()
                .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))
        })();
        match checked {
            Ok(identity) => self.source = Some(identity),
            Err(error) => self.fail(error),
        }
    }
}

impl Qwen4ExpArtifact {
    /// Same-FD full digest/index, with non-consumable optional expert capture.
    /// `retained_kar` is an observational owned FD, never KAR admission.
    pub fn open_shard0_with_expert_capture(
        path: &Path,
        expected_digest: &str,
        retained_kar: Option<&File>,
    ) -> Result<(VerifiedGgufFile, ProvisionalExpertSource), Box<dyn std::error::Error>> {
        gguf::open_expert_capture(path, expected_digest, retained_kar)
    }
    /// At the ORIGINAL selected bank boundary only: preceding genuine KAR,
    /// MTP and profile gates remain the caller's mandatory responsibility.
    pub fn adopt_resident_expert_capture(
        &mut self,
        mut capture: ProvisionalExpertSource,
    ) -> Result<ResidentExpertSourceReport, ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        if self.topology.block_count != 48 || self.topology.expert_count != 512 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        if let Some(error) = capture.error.take() {
            return Err(error);
        }
        if capture.cells.len() != BANKS
            || !capture.banks.is_empty()
            || capture.charged as u64 > SOURCE_CAP
        {
            return Err(ResidentExpertSourceError::Geometry);
        }
        let identity = capture.source.ok_or(ResidentExpertSourceError::Geometry)?;
        self.shards[0]
            .validate_capture_identity(identity)
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        // Revalidate EVERY bound descriptor before minting even the first final
        // tensor. Full finite admission still happens at each selected role.
        for (number, cell) in capture.cells.iter().enumerate() {
            let resolved = self
                .roles
                .get(&cell.descriptor.role)
                .ok_or(ResidentExpertSourceError::Geometry)?;
            if slot(cell.descriptor.role).map_err(ResidentExpertSourceError::Read)? != number
                || checked_descriptor(cell.descriptor.role, resolved)? != cell.descriptor
                || cell.covered != cell.bytes.len()
            {
                return Err(ResidentExpertSourceError::Geometry);
            }
            self.shards[0]
                .stream_tensor(cell.descriptor.tensor_number, 0, 0, |_| Ok(()))
                .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        }
        // Existing captured Boxes stay in place. Charge only the new small
        // shared owners/directory before any wrapping/publication.
        let retention = retention_metadata_bytes()?;
        capture.charged = capture
            .charged
            .checked_add(retention)
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        if capture.charged as u64 > SOURCE_CAP {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        let observed = memory_available()?;
        capture_admit(retention, 0, observed)?; // payload pages already resident
        for cell in capture.cells {
            let tensor = self.shards[0]
                .admit_captured_tensor(
                    identity,
                    cell.descriptor.tensor_number,
                    cell.bytes,
                    cell.charged_bytes,
                )
                .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
            capture.banks.push(Bank {
                descriptor: cell.descriptor,
                tensor: tensor.into_retained(),
            });
        }
        capture_admit(0, 0, memory_available()?)?;
        let report = ResidentExpertSourceReport {
            source_bytes: capture.source_bytes as u64,
            charged_bytes: capture.charged as u64,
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
            banks: Rc::new(capture.banks),
            report,
            copied_spans: Cell::new(0),
            copied_bytes: Cell::new(0),
        });
        Ok(report)
    }
}

#[cfg(test)]
impl ProvisionalExpertSource {
    pub(crate) fn test_cells(index: &TensorIndex) -> Self {
        let tensor = &index.tensors[0];
        let descriptor = BankDescriptor {
            role: TensorRole::Layer {
                layer: 0,
                role: LayerRole::FfnGateExperts,
            },
            tensor_number: 0,
            raw_kind: tensor.kind,
            absolute_start: index.summary.data_start + tensor.offset,
            file_size: index.summary.file_size,
            bytes: tensor.bytes as usize,
        };
        let mut capture = Self::empty();
        capture.cells.push(CapturedTensor {
            descriptor,
            bytes: vec![0; descriptor.bytes].into_boxed_slice(),
            charged_bytes: descriptor.bytes,
            covered: 0,
        });
        capture
    }
    pub(crate) fn test_bytes(&self) -> Option<&[u8]> {
        self.cells
            .first()
            .filter(|cell| cell.covered == cell.bytes.len())
            .map(|cell| &*cell.bytes)
    }
    pub(crate) fn test_discarded(&self) -> bool {
        self.error.is_some() && self.cells.is_empty()
    }
    pub(crate) fn test_memory(capacity: usize, future: usize, available: usize) -> bool {
        capture_admit(capacity, future, available).is_ok()
    }
    pub(crate) fn test_mint(
        self,
        source: &mut VerifiedGgufFile,
    ) -> Result<gguf::ResidentTensor, Box<dyn std::error::Error>> {
        // Transport-only fixture: this is NOT the production 144-bank adoption.
        if self.error.is_some() || self.cells.len() != 1 {
            return Err("incomplete capture".into());
        }
        let cell = self.cells.into_iter().next().ok_or("empty capture")?;
        if cell.covered != cell.bytes.len() {
            return Err("incomplete capture".into());
        }
        let identity = source.capture_source_identity()?;
        source.admit_captured_tensor(
            identity,
            cell.descriptor.tensor_number,
            cell.bytes,
            cell.charged_bytes,
        )
    }
}

struct IncrementalTensor {
    descriptor: BankDescriptor,
    bytes: Vec<u8>,
    charged_bytes: usize,
    covered: usize,
}
struct IncrementalCapture {
    cells: Vec<IncrementalTensor>,
    #[cfg(test)]
    test_available: Option<usize>,
}
impl IncrementalCapture {
    fn remaining_commitment(&self) -> Result<usize, ResidentExpertSourceError> {
        self.cells.iter().try_fold(0usize, |remaining, cell| {
            if cell.bytes.capacity() != cell.charged_bytes
                || cell.bytes.len() != cell.covered
                || cell.covered > cell.descriptor.bytes
                || cell.descriptor.bytes > cell.charged_bytes
            {
                return Err(ResidentExpertSourceError::Geometry);
            }
            remaining
                .checked_add(cell.charged_bytes - cell.bytes.len())
                .ok_or(ResidentExpertSourceError::MemoryAdmission)
        })
    }
    fn observe_inner(
        &mut self,
        position: u64,
        chunk: &[u8],
        mut available: impl FnMut() -> Result<usize, ResidentExpertSourceError>,
    ) -> Result<(), ResidentExpertSourceError> {
        let end = position
            .checked_add(chunk.len() as u64)
            .ok_or(ResidentExpertSourceError::Geometry)?;
        let mut remaining = self.remaining_commitment()?;
        for cell in &mut self.cells {
            let start = cell.descriptor.absolute_start;
            let bank_end = start
                .checked_add(cell.descriptor.bytes as u64)
                .ok_or(ResidentExpertSourceError::Geometry)?;
            let left = start.max(position);
            let right = bank_end.min(end);
            if left >= right {
                continue;
            }
            let offset =
                usize::try_from(left - start).map_err(|_| ResidentExpertSourceError::Geometry)?;
            let count =
                usize::try_from(right - left).map_err(|_| ResidentExpertSourceError::Geometry)?;
            let next = offset
                .checked_add(count)
                .ok_or(ResidentExpertSourceError::Geometry)?;
            if offset != cell.covered
                || offset != cell.bytes.len()
                || next > cell.descriptor.bytes
                || next > cell.bytes.capacity()
            {
                return Err(ResidentExpertSourceError::Geometry);
            }
            let source = usize::try_from(left - position)
                .map_err(|_| ResidentExpertSourceError::Geometry)?;
            let selected = chunk
                .get(
                    source
                        ..source
                            .checked_add(count)
                            .ok_or(ResidentExpertSourceError::Geometry)?,
                )
                .ok_or(ResidentExpertSourceError::Geometry)?;
            // Actual snapshot immediately BEFORE touching this span. All other
            // reserved banks and capacity slack stay committed; no VM credit.
            let next_remaining = remaining
                .checked_sub(count)
                .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
            capture_admit(remaining, FUTURE_OWNERS, available()?)?;
            cell.bytes.extend_from_slice(selected); // proven within reservation
            cell.covered = next;
            remaining = next_remaining;
        }
        Ok(())
    }
}

impl ProvisionalExpertSource {
    pub(crate) fn prepare_incremental(index: &TensorIndex, retained_kar: Option<&File>) -> Self {
        let mut capture = Self::empty();
        if let Err(error) = capture.prepare_incremental_inner(index, retained_kar) {
            capture.fail(error);
        }
        capture
    }
    fn prepare_incremental_inner(
        &mut self,
        index: &TensorIndex,
        retained_kar: Option<&File>,
    ) -> Result<(), ResidentExpertSourceError> {
        // Observation ONLY: seals/SHA/CRC stay at the original later KAR gate.
        // The keeper's already retained memfd pages are in MemAvailable, so its
        // 55 GiB is not also charged as a future allocation.
        let observed_kar = retained_kar
            .and_then(|file| file.metadata().ok())
            .filter(|metadata| metadata.is_file() && metadata.len() == RETAINED_KAR_BYTES)
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        let _ = observed_kar;
        if index.summary.file_size != PINNED_IDENTITIES[0].0 || index.tensors.len() != 1223 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        self.cells
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.banks
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut incremental_cells = Vec::new();
        incremental_cells
            .try_reserve_exact(BANKS)
            .map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.incremental = Some(IncrementalCapture {
            cells: incremental_cells,
            #[cfg(test)]
            test_available: None,
        });
        self.charged = self
            .cells
            .capacity()
            .checked_mul(size_of::<CapturedTensor>())
            .and_then(|n| n.checked_add(self.banks.capacity().checked_mul(size_of::<Bank>())?))
            .and_then(|n| {
                n.checked_add(
                    self.incremental
                        .as_ref()?
                        .cells
                        .capacity()
                        .checked_mul(size_of::<IncrementalTensor>())?,
                )
            })
            .and_then(|n| n.checked_add(size_of::<Self>() + size_of::<ResidentExpertBank>()))
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        // First geometry pass prevents allocation before complete closed layout.
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let descriptor = provisional_descriptor(index, TensorRole::Layer { layer, role })?;
                self.source_bytes = self
                    .source_bytes
                    .checked_add(descriptor.bytes)
                    .ok_or(ResidentExpertSourceError::Geometry)?;
            }
        }
        let planned = self
            .charged
            .checked_add(self.source_bytes)
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        self.observed = memory_available()?;
        capture_admit(planned, FUTURE_OWNERS, self.observed)?;
        let mut remaining = self.source_bytes;
        for layer in 0..48 {
            for role in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ] {
                let descriptor = provisional_descriptor(index, TensorRole::Layer { layer, role })?;
                for previous in &self
                    .incremental
                    .as_ref()
                    .ok_or(ResidentExpertSourceError::Geometry)?
                    .cells
                {
                    let left = previous.descriptor.absolute_start;
                    let right = left + previous.descriptor.bytes as u64;
                    let start = descriptor.absolute_start;
                    let end = start + descriptor.bytes as u64;
                    if left < end && start < right {
                        return Err(ResidentExpertSourceError::Geometry);
                    }
                }
                // Reserved but untouched pages remain a full commitment. Unlike the
                // original zero-fill, reserve does not make them resident yet.
                let committed = self
                    .charged
                    .checked_add(remaining)
                    .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
                capture_admit(committed, FUTURE_OWNERS, memory_available()?)?;
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(descriptor.bytes)
                    .map_err(|_| ResidentExpertSourceError::Allocation)?;
                let charged_bytes = bytes.capacity();
                self.charged = self
                    .charged
                    .checked_add(charged_bytes)
                    .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
                if self.charged as u64 > SOURCE_CAP {
                    return Err(ResidentExpertSourceError::MemoryAdmission);
                }
                capture_admit(
                    self.charged
                        .checked_add(
                            remaining
                                .checked_sub(descriptor.bytes)
                                .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
                        )
                        .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
                    FUTURE_OWNERS,
                    memory_available()?,
                )?;
                self.incremental
                    .as_mut()
                    .ok_or(ResidentExpertSourceError::Geometry)?
                    .cells
                    .push(IncrementalTensor {
                        descriptor,
                        bytes,
                        charged_bytes,
                        covered: 0,
                    });
                remaining -= descriptor.bytes;
            }
        }
        capture_admit(self.charged, FUTURE_OWNERS, memory_available()?)?;
        Ok(())
    }
    fn finish_incremental(
        &mut self,
        source: &VerifiedGgufFile,
    ) -> Result<(), ResidentExpertSourceError> {
        let incremental = self
            .incremental
            .as_ref()
            .ok_or(ResidentExpertSourceError::Geometry)?;
        if !self.cells.is_empty()
            || incremental.cells.len() != BANKS
            || self.cells.capacity() < incremental.cells.len()
        {
            return Err(ResidentExpertSourceError::Geometry);
        }
        for cell in &incremental.cells {
            if cell.covered != cell.descriptor.bytes
                || cell.bytes.len() != cell.descriptor.bytes
                || cell.bytes.capacity() != cell.charged_bytes
                || provisional_descriptor(source.index(), cell.descriptor.role)? != cell.descriptor
            {
                return Err(ResidentExpertSourceError::Geometry);
            }
        }
        // Original whole SHA/strict index completed before bind calls this.
        // Move only fully initialized spans into the unchanged opaque gate.
        let incremental = self
            .incremental
            .take()
            .ok_or(ResidentExpertSourceError::Geometry)?;
        for cell in incremental.cells {
            self.cells.push(CapturedTensor {
                descriptor: cell.descriptor,
                bytes: cell.bytes.into_boxed_slice(),
                charged_bytes: cell.charged_bytes,
                covered: cell.covered,
            });
        }
        Ok(())
    }
}
impl Qwen4ExpArtifact {
    /// Separately selected incremental capture; original prezeroed API remains.
    pub fn open_shard0_with_expert_capture_incremental(
        path: &Path,
        expected_digest: &str,
        retained_kar: Option<&File>,
    ) -> Result<(VerifiedGgufFile, ProvisionalExpertSource), Box<dyn std::error::Error>> {
        gguf::open_incremental_expert_capture(path, expected_digest, retained_kar)
    }
}

#[cfg(test)]
impl ProvisionalExpertSource {
    fn test_incremental_cells(index: &TensorIndex) -> Self {
        let mut capture = Self::test_cells(index);
        let original = capture.cells.pop().unwrap();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(original.descriptor.bytes).unwrap();
        let charged_bytes = bytes.capacity();
        capture.incremental = Some(IncrementalCapture {
            cells: vec![IncrementalTensor {
                descriptor: original.descriptor,
                bytes,
                charged_bytes,
                covered: 0,
            }],
            test_available: Some(usize::MAX),
        });
        capture
    }
    fn test_remaining_commitment(&self) -> Result<usize, ResidentExpertSourceError> {
        self.incremental
            .as_ref()
            .ok_or(ResidentExpertSourceError::Geometry)?
            .remaining_commitment()
    }
    fn test_observe_inner(
        &mut self,
        position: u64,
        chunk: &[u8],
        available: impl FnMut() -> Result<usize, ResidentExpertSourceError>,
    ) -> Result<(), ResidentExpertSourceError> {
        self.incremental
            .as_mut()
            .ok_or(ResidentExpertSourceError::Geometry)?
            .observe_inner(position, chunk, available)
    }
    fn test_incremental_bytes(&self) -> Option<&[u8]> {
        self.incremental
            .as_ref()?
            .cells
            .first()
            .filter(|cell| {
                cell.covered == cell.descriptor.bytes && cell.bytes.len() == cell.descriptor.bytes
            })
            .map(|cell| cell.bytes.as_slice())
    }
    fn test_incremental_mint(
        mut self,
        source: &mut VerifiedGgufFile,
    ) -> Result<gguf::ResidentTensor, Box<dyn std::error::Error>> {
        // Transport-only actual tiny source; never production144-bank adoption.
        if self.error.is_some() {
            return Err("failed capture".into());
        }
        let mut incremental = self
            .incremental
            .take()
            .ok_or("missing incremental capture")?;
        if incremental.cells.len() != 1 {
            return Err("not one fixture span".into());
        }
        let cell = incremental.cells.pop().ok_or("missing span")?;
        if cell.covered != cell.descriptor.bytes || cell.bytes.len() != cell.descriptor.bytes {
            return Err("incomplete capture".into());
        }
        let identity = source.capture_source_identity()?;
        source.admit_captured_tensor(
            identity,
            cell.descriptor.tensor_number,
            cell.bytes.into_boxed_slice(),
            cell.charged_bytes,
        )
    }
}
#[cfg(test)]
#[path = "qwen4exp_digest_capture_incremental_sdet.rs"]
mod incremental_sdet;
