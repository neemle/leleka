//! Incremental variant of the provisional expert capture: reserves cells and tables up front and lets them grow
//! as chunks arrive; also Qwen4ExpArtifact::open_shard0_with_expert_capture_incremental.

use super::{
    BANKS, CAPTURE_LAYERS, Bank, BankDescriptor, CapturedTensor, FUTURE_OWNERS, File, IncrementalCapture, IncrementalTensor,
    PINNED_IDENTITIES, Path, ProvisionalExpertSource, Qwen4ExpArtifact, ResidentExpertBank, ResidentExpertSourceError,
    TensorIndex, VerifiedGgufFile, capture_admit, check_retained_kar, expert_roles, gguf, memory_available,
    provisional_descriptor, size_of,
};

impl ProvisionalExpertSource {
    pub(crate) fn prepare_incremental(index: &TensorIndex, retained_kar: Option<&File>) -> Self {
        let mut capture = Self::empty();
        if let Err(error) = capture.prepare_incremental_inner(index, retained_kar) {
            capture.fail(error);
        }
        capture
    }
    pub(super) fn prepare_incremental_inner(
        &mut self,
        index: &TensorIndex,
        retained_kar: Option<&File>,
    ) -> Result<(), ResidentExpertSourceError> {
        check_retained_kar(retained_kar)?;
        if index.summary.file_size != PINNED_IDENTITIES[0].0 || index.tensors.len() != 1223 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        self.reserve_incremental_tables()?;
        // First geometry pass prevents allocation before complete closed layout.
        self.plan_and_admit(index)?;
        self.reserve_incremental_cells(index)
    }

    /// Reserves the cell of every expert tensor under the memory admission, then admits the finished reservation.
    fn reserve_incremental_cells(&mut self, index: &TensorIndex) -> Result<(), ResidentExpertSourceError> {
        let mut remaining = self.source_bytes;
        for role in expert_roles(CAPTURE_LAYERS) {
            let descriptor = provisional_descriptor(index, role)?;
            self.check_incremental_disjoint(&descriptor)?;
            remaining = self.reserve_incremental_cell(descriptor, remaining)?;
        }
        capture_admit(self.charged, FUTURE_OWNERS, memory_available()?)
    }

    /// Room for the cell, bank and incremental tables, charged with the size of the capture itself.
    fn reserve_incremental_tables(&mut self) -> Result<(), ResidentExpertSourceError> {
        self.cells.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.banks.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let mut incremental_cells = Vec::new();
        incremental_cells.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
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
                n.checked_add(self.incremental.as_ref()?.cells.capacity().checked_mul(size_of::<IncrementalTensor>())?)
            })
            .and_then(|n| n.checked_add(size_of::<Self>() + size_of::<ResidentExpertBank>()))
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        Ok(())
    }

    /// The descriptor's file range overlaps none of the cells reserved so far.
    fn check_incremental_disjoint(&self, descriptor: &BankDescriptor) -> Result<(), ResidentExpertSourceError> {
        for previous in &self.incremental.as_ref().ok_or(ResidentExpertSourceError::Geometry)?.cells {
            let left = previous.descriptor.absolute_start;
            let right = left + previous.descriptor.bytes as u64;
            let start = descriptor.absolute_start;
            let end = start + descriptor.bytes as u64;
            if left < end && start < right {
                return Err(ResidentExpertSourceError::Geometry);
            }
        }
        Ok(())
    }

    /// Admits, reserves and charges the cell of one tensor; returns the bytes still to reserve after it.
    fn reserve_incremental_cell(
        &mut self,
        descriptor: BankDescriptor,
        remaining: usize,
    ) -> Result<usize, ResidentExpertSourceError> {
        // Reserved but untouched pages remain a full commitment. Unlike the
        // original zero-fill, reserve does not make them resident yet.
        let committed = self.charged.checked_add(remaining).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        capture_admit(committed, FUTURE_OWNERS, memory_available()?)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(descriptor.bytes).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let charged_bytes = bytes.capacity();
        self.charge(charged_bytes)?;
        let rest = self.admit_rest(remaining, descriptor.bytes)?;
        let cells = &mut self.incremental.as_mut().ok_or(ResidentExpertSourceError::Geometry)?.cells;
        cells.push(IncrementalTensor { descriptor, bytes, charged_bytes, covered: 0 });
        Ok(rest)
    }

    /// The bytes left to reserve after `taken`, once the charged total plus them is admitted.
    fn admit_rest(&self, remaining: usize, taken: usize) -> Result<usize, ResidentExpertSourceError> {
        let rest = remaining.checked_sub(taken).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        let total = self.charged.checked_add(rest).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        capture_admit(total, FUTURE_OWNERS, memory_available()?)?;
        Ok(rest)
    }

    pub(super) fn finish_incremental(&mut self, source: &VerifiedGgufFile) -> Result<(), ResidentExpertSourceError> {
        self.check_incremental_complete(source)?;
        // Original whole SHA/strict index completed before bind calls this.
        // Move only fully initialized spans into the unchanged opaque gate.
        let incremental = self.incremental.take().ok_or(ResidentExpertSourceError::Geometry)?;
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

    /// Every incremental cell is fully written, exactly as large as charged, and still the source's descriptor.
    fn check_incremental_complete(&self, source: &VerifiedGgufFile) -> Result<(), ResidentExpertSourceError> {
        let incremental = self.incremental.as_ref().ok_or(ResidentExpertSourceError::Geometry)?;
        if !self.cells.is_empty() || incremental.cells.len() != BANKS || self.cells.capacity() < incremental.cells.len()
        {
            return Err(ResidentExpertSourceError::Geometry);
        }
        for cell in &incremental.cells {
            if !incremental_cell_complete(cell, source)? {
                return Err(ResidentExpertSourceError::Geometry);
            }
        }
        Ok(())
    }
}

fn incremental_cell_complete(
    cell: &IncrementalTensor,
    source: &VerifiedGgufFile,
) -> Result<bool, ResidentExpertSourceError> {
    Ok(cell.covered == cell.descriptor.bytes
        && cell.bytes.len() == cell.descriptor.bytes
        && cell.bytes.capacity() == cell.charged_bytes
        && provisional_descriptor(source.index(), cell.descriptor.role)? == cell.descriptor)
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
