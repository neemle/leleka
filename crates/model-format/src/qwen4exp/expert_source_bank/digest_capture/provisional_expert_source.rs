//! ProvisionalExpertSource: a non-readable capture of the routed-expert tensors while shard 0 is digested. Plans
//! cells under memory admission, copies observed chunks in file order, binds the verified file, checks retained KAR.

use super::{
    BANKS, CAPTURE_LAYERS, Bank, BankDescriptor, BindingError, CapturedTensor, FUTURE_OWNERS, File, PINNED_IDENTITIES,
    ProvisionalExpertSource, RETAINED_KAR_BYTES, ResidentExpertBank, ResidentExpertSourceError, SOURCE_CAP,
    TensorIndex, VerifiedGgufFile, capture_admit, expert_roles, memory_available, provisional_descriptor, size_of,
};

impl ProvisionalExpertSource {
    pub(super) fn empty() -> Self {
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
    pub(super) fn fail(&mut self, error: ResidentExpertSourceError) {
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
    pub(super) fn prepare_inner(
        &mut self,
        index: &TensorIndex,
        retained_kar: Option<&File>,
    ) -> Result<(), ResidentExpertSourceError> {
        check_retained_kar(retained_kar)?;
        if index.summary.file_size != PINNED_IDENTITIES[0].0 || index.tensors.len() != 1223 {
            return Err(ResidentExpertSourceError::Geometry);
        }
        self.reserve_tables()?;
        // First geometry pass prevents allocation before complete closed layout.
        self.plan_and_admit(index)?;
        self.capture_cells(index)
    }

    /// Allocates the cell of every expert tensor under the memory admission, then admits the finished capture.
    fn capture_cells(&mut self, index: &TensorIndex) -> Result<(), ResidentExpertSourceError> {
        let mut remaining = self.source_bytes;
        for role in expert_roles(CAPTURE_LAYERS) {
            let descriptor = provisional_descriptor(index, role)?;
            self.check_disjoint(&descriptor)?;
            remaining = self.allocate_cell(descriptor, remaining)?;
        }
        capture_admit(0, FUTURE_OWNERS, memory_available()?)
    }

    /// The geometry pass over every expert tensor, then the admission of the whole plan against the memory observed.
    pub(super) fn plan_and_admit(&mut self, index: &TensorIndex) -> Result<(), ResidentExpertSourceError> {
        self.add_source_bytes(index)?;
        let planned = self.charged.checked_add(self.source_bytes).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        self.observed = memory_available()?;
        capture_admit(planned, FUTURE_OWNERS, self.observed)
    }

    /// First geometry pass: the bytes of every expert tensor, summed into `source_bytes`.
    pub(super) fn add_source_bytes(&mut self, index: &TensorIndex) -> Result<(), ResidentExpertSourceError> {
        for role in expert_roles(CAPTURE_LAYERS) {
            let descriptor = provisional_descriptor(index, role)?;
            self.source_bytes =
                self.source_bytes.checked_add(descriptor.bytes).ok_or(ResidentExpertSourceError::Geometry)?;
        }
        Ok(())
    }

    /// Adds an allocation to the charged total, which must stay within the source cap.
    pub(super) fn charge(&mut self, charged_bytes: usize) -> Result<(), ResidentExpertSourceError> {
        self.charged = self.charged.checked_add(charged_bytes).ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        if self.charged as u64 > SOURCE_CAP {
            return Err(ResidentExpertSourceError::MemoryAdmission);
        }
        Ok(())
    }

    /// Room for the cell and bank tables, charged with the size of the capture itself.
    fn reserve_tables(&mut self) -> Result<(), ResidentExpertSourceError> {
        self.cells.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.banks.try_reserve_exact(BANKS).map_err(|_| ResidentExpertSourceError::Allocation)?;
        self.charged = self
            .cells
            .capacity()
            .checked_mul(size_of::<CapturedTensor>())
            .and_then(|n| n.checked_add(self.banks.capacity().checked_mul(size_of::<Bank>())?))
            .and_then(|n| n.checked_add(size_of::<Self>() + size_of::<ResidentExpertBank>()))
            .ok_or(ResidentExpertSourceError::MemoryAdmission)?;
        Ok(())
    }

    /// The descriptor's file range overlaps none of the cells captured so far.
    fn check_disjoint(&self, descriptor: &BankDescriptor) -> Result<(), ResidentExpertSourceError> {
        for previous in &self.cells {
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

    /// Admits, allocates and charges the cell of one tensor; returns the bytes still to allocate after it.
    fn allocate_cell(
        &mut self,
        descriptor: BankDescriptor,
        remaining: usize,
    ) -> Result<usize, ResidentExpertSourceError> {
        capture_admit(remaining, FUTURE_OWNERS, memory_available()?)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(descriptor.bytes).map_err(|_| ResidentExpertSourceError::Allocation)?;
        let charged_bytes = bytes.capacity();
        self.charge(charged_bytes)?;
        capture_admit(
            remaining
                .checked_sub(descriptor.bytes)
                .and_then(|n| n.checked_add(charged_bytes))
                .ok_or(ResidentExpertSourceError::MemoryAdmission)?,
            FUTURE_OWNERS,
            memory_available()?,
        )?;
        bytes.resize(descriptor.bytes, 0);
        self.cells.push(CapturedTensor { descriptor, bytes: bytes.into_boxed_slice(), charged_bytes, covered: 0 });
        Ok(remaining - descriptor.bytes)
    }
    pub(crate) fn observe(&mut self, position: u64, chunk: &[u8]) {
        if self.incremental.is_some() {
            self.observe_incremental(position, chunk);
            return;
        }
        if self.error.is_some() {
            return;
        }
        if let Err(error) = self.copy_chunk(position, chunk) {
            self.fail(error);
        }
    }

    fn observe_incremental(&mut self, position: u64, chunk: &[u8]) {
        let Some(incremental) = &mut self.incremental else {
            return;
        };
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
    }

    /// Copies the part of the chunk that lies inside each cell; the cells must fill up in file order.
    fn copy_chunk(&mut self, position: u64, chunk: &[u8]) -> Result<(), ResidentExpertSourceError> {
        let end = position.checked_add(chunk.len() as u64).ok_or(ResidentExpertSourceError::Geometry)?;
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
                return Err(ResidentExpertSourceError::Geometry);
            }
            let source = (left - position) as usize;
            cell.bytes[offset..offset + count].copy_from_slice(&chunk[source..source + count]);
            cell.covered += count;
        }
        Ok(())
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
                    || provisional_descriptor(source.index(), cell.descriptor.role)? != cell.descriptor
                {
                    return Err(ResidentExpertSourceError::Geometry);
                }
            }
            source.capture_source_identity().map_err(|error| ResidentExpertSourceError::Read(BindingError::Io(error)))
        })();
        match checked {
            Ok(identity) => self.source = Some(identity),
            Err(error) => self.fail(error),
        }
    }
}

/// Observation ONLY: seals/SHA/CRC stay at the original later KAR gate.
/// The keeper's already retained memfd pages are in MemAvailable, so its
/// 55 GiB is not also charged as a future allocation.
pub(super) fn check_retained_kar(retained_kar: Option<&File>) -> Result<(), ResidentExpertSourceError> {
    retained_kar
        .and_then(|file| file.metadata().ok())
        .filter(|metadata| metadata.is_file() && metadata.len() == RETAINED_KAR_BYTES)
        .map(|_| ())
        .ok_or(ResidentExpertSourceError::MemoryAdmission)
}
