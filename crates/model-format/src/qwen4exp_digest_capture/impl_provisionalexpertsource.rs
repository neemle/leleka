//! Moved out of the parent module by STRA-338: impl ProvisionalExpertSource.

#[allow(unused_imports)]
use super::*;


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
