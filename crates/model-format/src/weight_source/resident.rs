//! A retained or mapped tensor of a verified GGUF shard seen through the port. The tensor already owns its bytes
//! (an owned buffer, a huge-page buffer or a file mapping); this adapter only lends slices of them.
use super::{Region, Verification, WeightError, WeightIdentity, WeightSource, bounded};
use crate::gguf::{ResidentTensor, VerifiedGgufFile};
use std::{io, ops::Range};

pub struct ResidentWeightSource {
    tensor: ResidentTensor,
    identity: WeightIdentity,
}

impl ResidentWeightSource {
    fn from_tensor(tensor: ResidentTensor, artifact_sha256: [u8; 32]) -> Self {
        let identity = WeightIdentity {
            sha256: artifact_sha256,
            bytes: tensor.retained_bytes().len() as u64,
            verification: Verification::FullPass,
            backing: tensor.backing(),
        };
        Self { tensor, identity }
    }
}

impl WeightSource for ResidentWeightSource {
    fn identity(&self) -> WeightIdentity {
        self.identity
    }

    fn region(&self, range: Range<u64>) -> Result<Region<'_>, WeightError> {
        let bytes = self.tensor.retained_bytes();
        let range = bounded(&range, bytes.len() as u64)?;
        Ok(Region::Resident(&bytes[range]))
    }
}

fn unavailable<E>(_: E) -> WeightError {
    WeightError::Io(io::ErrorKind::Other)
}

impl VerifiedGgufFile {
    /// The tensor as a read-only mapping of this verified file: no RAM is committed for it, the OS file cache holds
    /// the bytes. The same call `map_resident_tensor` makes, with the result seen through the port.
    #[cfg(any(target_os = "linux", windows))]
    pub fn mapped_tensor_source(
        &mut self,
        tensor_number: usize,
    ) -> Result<ResidentWeightSource, WeightError> {
        let tensor = self
            .map_resident_tensor(tensor_number)
            .map_err(unavailable)?;
        Ok(ResidentWeightSource::from_tensor(
            tensor,
            self.artifact_sha256(),
        ))
    }

    /// The tensor as an owned copy in RAM (a huge-page buffer when `LELEKA_HUGEPAGES` selects it), at most
    /// `capacity_ceiling` bytes. The same call `load_resident_tensor` makes.
    pub fn retained_tensor_source(
        &mut self,
        tensor_number: usize,
        capacity_ceiling: usize,
    ) -> Result<ResidentWeightSource, WeightError> {
        let tensor = self
            .load_resident_tensor(tensor_number, capacity_ceiling)
            .map_err(unavailable)?;
        Ok(ResidentWeightSource::from_tensor(
            tensor,
            self.artifact_sha256(),
        ))
    }
}
