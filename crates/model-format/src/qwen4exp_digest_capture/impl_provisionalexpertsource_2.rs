//! Moved out of the parent module by STRA-338: impl ProvisionalExpertSource, impl Qwen4ExpArtifact.

#[allow(unused_imports)]
use super::*;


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
    pub(super) fn finish_incremental(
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
