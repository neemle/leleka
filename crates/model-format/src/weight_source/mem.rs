//! The test double: a source that owns a small buffer or borrows static bytes.
use super::{
    BackingKind, Region, Verification, WeightError, WeightIdentity, WeightSource, bounded,
};
use sha2::{Digest, Sha256};
use std::{borrow::Cow, ops::Range};

pub struct MemWeightSource {
    bytes: Cow<'static, [u8]>,
    identity: WeightIdentity,
}

impl MemWeightSource {
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::new(Cow::Owned(bytes))
    }

    pub fn from_static(bytes: &'static [u8]) -> Self {
        Self::new(Cow::Borrowed(bytes))
    }

    fn new(bytes: Cow<'static, [u8]>) -> Self {
        let identity = WeightIdentity {
            sha256: Sha256::digest(&bytes).into(),
            bytes: bytes.len() as u64,
            verification: Verification::FullPass,
            backing: BackingKind::Memory,
        };
        Self { bytes, identity }
    }
}

impl WeightSource for MemWeightSource {
    fn identity(&self) -> WeightIdentity {
        self.identity
    }

    fn region(&self, range: Range<u64>) -> Result<Region<'_>, WeightError> {
        let range = bounded(&range, self.identity.bytes)?;
        Ok(Region::Resident(&self.bytes[range]))
    }
}
