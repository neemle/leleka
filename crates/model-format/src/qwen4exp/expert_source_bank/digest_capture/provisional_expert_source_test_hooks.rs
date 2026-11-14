//! Test-only constructors and probes of ProvisionalExpertSource for the incremental capture (cell setup, remaining
//! commitment, observe), so the capture tests can drive it without a full model.

#[cfg(test)]
use super::{
    IncrementalCapture, IncrementalTensor, ProvisionalExpertSource, ResidentExpertSourceError, TensorIndex,
    VerifiedGgufFile, gguf,
};

#[cfg(test)]
impl ProvisionalExpertSource {
    pub(super) fn test_incremental_cells(index: &TensorIndex) -> Self {
        let mut capture = Self::test_cells(index);
        let original = capture.cells.pop().unwrap();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(original.descriptor.bytes).unwrap();
        let charged_bytes = bytes.capacity();
        capture.incremental = Some(IncrementalCapture {
            cells: vec![IncrementalTensor { descriptor: original.descriptor, bytes, charged_bytes, covered: 0 }],
            test_available: Some(usize::MAX),
        });
        capture
    }
    pub(super) fn test_remaining_commitment(&self) -> Result<usize, ResidentExpertSourceError> {
        self.incremental.as_ref().ok_or(ResidentExpertSourceError::Geometry)?.remaining_commitment()
    }
    pub(super) fn test_observe_inner(
        &mut self,
        position: u64,
        chunk: &[u8],
        available: impl FnMut() -> Result<usize, ResidentExpertSourceError>,
    ) -> Result<(), ResidentExpertSourceError> {
        self.incremental.as_mut().ok_or(ResidentExpertSourceError::Geometry)?.observe_inner(position, chunk, available)
    }
    pub(super) fn test_incremental_bytes(&self) -> Option<&[u8]> {
        self.incremental
            .as_ref()?
            .cells
            .first()
            .filter(|cell| cell.covered == cell.descriptor.bytes && cell.bytes.len() == cell.descriptor.bytes)
            .map(|cell| cell.bytes.as_slice())
    }
    pub(super) fn test_incremental_mint(
        mut self,
        source: &mut VerifiedGgufFile,
    ) -> Result<gguf::ResidentTensor, Box<dyn std::error::Error>> {
        // Transport-only actual tiny source; never production144-bank adoption.
        if self.error.is_some() {
            return Err("failed capture".into());
        }
        let mut incremental = self.incremental.take().ok_or("missing incremental capture")?;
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
