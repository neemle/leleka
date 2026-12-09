//! Artifact-side capture: open shard 0 with expert capture, revalidate every descriptor and adopt the capture as
//! retained resident banks at the bank boundary; also IncrementalCapture chunk appends and test-only helpers.

use super::{
    BANKS, Bank, BindingError, CapturedTensor, Cell, FUTURE_HEADROOM, FUTURE_OWNERS, File, IncrementalCapture,
    IncrementalTensor, Path, ProvisionalExpertSource, Qwen4ExpArtifact, Rc, ResidentExpertBank,
    ResidentExpertSourceError, ResidentExpertSourceReport, SOURCE_CAP, VerifiedGgufFile, capture_admit,
    checked_descriptor, gguf, memory_available, retention_metadata_bytes, slot,
};
#[cfg(test)]
use super::{BankDescriptor, LayerRole, TensorIndex, TensorRole};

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
        self.check_capture_admissible(&mut capture)?;
        let identity = self.revalidate_capture(&capture)?;
        let observed = charge_retention(&mut capture)?;
        self.mint_banks(&mut capture, identity)?;
        capture_admit(0, 0, memory_available()?)?;
        Ok(self.publish_resident_experts(capture, observed))
    }

    /// The model is not already enabled and fits the closed layout, and the capture ended without error.
    fn check_capture_admissible(&self, capture: &mut ProvisionalExpertSource) -> Result<(), ResidentExpertSourceError> {
        if self.resident_experts.is_some() {
            return Err(ResidentExpertSourceError::AlreadyEnabled);
        }
        if self.topology.block_count != 48 || self.topology.expert_count != 512 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        if let Some(error) = capture.error.take() {
            return Err(error);
        }
        if capture.cells.len() != BANKS || !capture.banks.is_empty() || capture.charged as u64 > SOURCE_CAP {
            return Err(ResidentExpertSourceError::Geometry);
        }
        Ok(())
    }

    /// Revalidate EVERY bound descriptor before minting even the first final
    /// tensor. Full finite admission still happens at each selected role.
    fn revalidate_capture(&mut self, capture: &ProvisionalExpertSource) -> Result<u64, ResidentExpertSourceError> {
        let identity = capture.source.ok_or(ResidentExpertSourceError::Geometry)?;
        self.shards[0]
            .validate_capture_identity(identity)
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
        for (number, cell) in capture.cells.iter().enumerate() {
            self.revalidate_cell(number, cell)?;
        }
        Ok(identity)
    }

    fn revalidate_cell(&mut self, number: usize, cell: &CapturedTensor) -> Result<(), ResidentExpertSourceError> {
        let resolved = self.roles.get(&cell.descriptor.role).ok_or(ResidentExpertSourceError::Geometry)?;
        if slot(cell.descriptor.role).map_err(ResidentExpertSourceError::Read)? != number
            || checked_descriptor(cell.descriptor.role, resolved)? != cell.descriptor
            || cell.covered != cell.bytes.len()
        {
            return Err(ResidentExpertSourceError::Geometry);
        }
        self.shards[0]
            .stream_tensor(cell.descriptor.tensor_number, 0, 0, |_| Ok(()))
            .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))
    }

    /// Existing captured Boxes stay in place: each becomes a retained bank tensor of the source.
    fn mint_banks(
        &mut self,
        capture: &mut ProvisionalExpertSource,
        identity: u64,
    ) -> Result<(), ResidentExpertSourceError> {
        for cell in std::mem::take(&mut capture.cells) {
            let tensor = self.shards[0]
                .admit_captured_tensor(identity, cell.descriptor.tensor_number, cell.bytes, cell.charged_bytes)
                .map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))?;
            capture.banks.push(Bank { descriptor: cell.descriptor, tensor: tensor.into_retained() });
        }
        Ok(())
    }

    fn publish_resident_experts(
        &mut self,
        capture: ProvisionalExpertSource,
        observed: usize,
    ) -> ResidentExpertSourceReport {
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
        report
    }
}

/// Charge only the new small shared owners/directory before any wrapping/publication; returns the observed
/// available memory.
fn charge_retention(capture: &mut ProvisionalExpertSource) -> Result<usize, ResidentExpertSourceError> {
    let retention = retention_metadata_bytes(BANKS)?;
    capture.charged = capture.charged.checked_add(retention).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    if capture.charged as u64 > SOURCE_CAP {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    let observed = memory_available()?;
    capture_admit(retention, 0, observed)?; // payload pages already resident
    Ok(observed)
}

#[cfg(test)]
impl ProvisionalExpertSource {
    pub(crate) fn test_cells(index: &TensorIndex) -> Self {
        let tensor = &index.tensors[0];
        let descriptor = BankDescriptor {
            role: TensorRole::Layer { layer: 0, role: LayerRole::FfnGateExperts },
            tensor_number: 0,
            raw_kind: tensor.kind,
            experts: 1,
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
        self.cells.first().filter(|cell| cell.covered == cell.bytes.len()).map(|cell| &*cell.bytes)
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
        source.admit_captured_tensor(identity, cell.descriptor.tensor_number, cell.bytes, cell.charged_bytes)
    }
}
impl IncrementalCapture {
    pub(super) fn remaining_commitment(&self) -> Result<usize, ResidentExpertSourceError> {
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
    pub(super) fn observe_inner(
        &mut self,
        position: u64,
        chunk: &[u8],
        mut available: impl FnMut() -> Result<usize, ResidentExpertSourceError>,
    ) -> Result<(), ResidentExpertSourceError> {
        let end = position.checked_add(chunk.len() as u64).ok_or(ResidentExpertSourceError::Geometry)?;
        let mut remaining = self.remaining_commitment()?;
        for cell in &mut self.cells {
            let Some(span) = cell_overlap(cell, position, end)? else {
                continue;
            };
            remaining = append_span(cell, &span, chunk, remaining, &mut available)?;
        }
        Ok(())
    }
}

/// The part of a chunk that falls inside one cell: where it goes in the cell, how long it is, where it starts in the
/// chunk.
struct ChunkSpan {
    offset: usize,
    count: usize,
    source: usize,
    next: usize,
}

fn cell_overlap(
    cell: &IncrementalTensor,
    position: u64,
    end: u64,
) -> Result<Option<ChunkSpan>, ResidentExpertSourceError> {
    let start = cell.descriptor.absolute_start;
    let bank_end = start.checked_add(cell.descriptor.bytes as u64).ok_or(ResidentExpertSourceError::Geometry)?;
    let left = start.max(position);
    let right = bank_end.min(end);
    if left >= right {
        return Ok(None);
    }
    let offset = usize::try_from(left - start).map_err(|_| ResidentExpertSourceError::Geometry)?;
    let count = usize::try_from(right - left).map_err(|_| ResidentExpertSourceError::Geometry)?;
    let next = offset.checked_add(count).ok_or(ResidentExpertSourceError::Geometry)?;
    let source = usize::try_from(left - position).map_err(|_| ResidentExpertSourceError::Geometry)?;
    Ok(Some(ChunkSpan { offset, count, source, next }))
}

/// The span continues exactly where the cell stopped, inside the descriptor and the reservation.
fn span_fits(cell: &IncrementalTensor, span: &ChunkSpan) -> bool {
    span.offset == cell.covered
        && span.offset == cell.bytes.len()
        && span.next <= cell.descriptor.bytes
        && span.next <= cell.bytes.capacity()
}

/// Appends the span to the cell after the memory admission; returns the commitment that is left.
fn append_span(
    cell: &mut IncrementalTensor,
    span: &ChunkSpan,
    chunk: &[u8],
    remaining: usize,
    available: &mut impl FnMut() -> Result<usize, ResidentExpertSourceError>,
) -> Result<usize, ResidentExpertSourceError> {
    if !span_fits(cell, span) {
        return Err(ResidentExpertSourceError::Geometry);
    }
    let selected = chunk
        .get(span.source..span.source.checked_add(span.count).ok_or(ResidentExpertSourceError::Geometry)?)
        .ok_or(ResidentExpertSourceError::Geometry)?;
    // Actual snapshot immediately BEFORE touching this span. All other
    // reserved banks and capacity slack stay committed; no VM credit.
    let next_remaining = remaining.checked_sub(span.count).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    capture_admit(remaining, FUTURE_OWNERS, available()?)?;
    cell.bytes.extend_from_slice(selected); // proven within reservation
    cell.covered = span.next;
    Ok(next_remaining)
}
