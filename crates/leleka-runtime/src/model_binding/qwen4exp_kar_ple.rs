//! Explicit, immutable experimental PLE source. This module never owns CUDA or sessions.
#![allow(dead_code)]
use super::qwen4exp_input::{BindingIdentity, InputBindingError, InputResult, PLE_ROWS};
use leleka_model_format::kar::{KarError, VerifiedKarPleArtifact};
use std::cell::RefCell;

pub(crate) struct KarRowPacket {
    payload: [u8; 50],
    partition: u16,
}
impl KarRowPacket {
    pub(crate) fn payload(&self) -> &[u8; 50] {
        &self.payload
    }
    pub(crate) fn partition(&self) -> u16 {
        self.partition
    }
}
pub(crate) struct KarPleBinding {
    identity: BindingIdentity,
    archive: RefCell<VerifiedKarPleArtifact>,
    archive_digest: [u8; 32],
    profile_digest: [u8; 32],
    books: Box<[[u16; 4]]>,
}
impl KarPleBinding {
    pub(crate) fn new(
        identity: &BindingIdentity,
        archive: VerifiedKarPleArtifact,
    ) -> InputResult<Self> {
        // These are the same immutable source pins as Qwen4ExpArtifact. A label is insufficient.
        const NATIVE: [[u8; 32]; 2] = NATIVE_DIGESTS;
        if archive.row_count() != PLE_ROWS || archive.native_shard_sha256() != &NATIVE {
            return Err(InputBindingError::Metadata);
        }
        let mut books = Vec::new();
        books
            .try_reserve_exact(archive.partition_books().len())
            .map_err(|_| InputBindingError::Allocation)?;
        books.extend_from_slice(archive.partition_books());
        if books.is_empty() || books.len() > 65535 {
            return Err(InputBindingError::Geometry);
        }
        Ok(Self {
            identity: identity.clone(),
            archive_digest: *archive.archive_sha256(),
            profile_digest: *archive.profile_sha256(),
            books: books.into_boxed_slice(),
            archive: RefCell::new(archive),
        })
    }
    pub(crate) fn identity(&self) -> BindingIdentity {
        self.identity.clone()
    }
    pub(crate) fn matches(&self, identity: &BindingIdentity) -> bool {
        self.identity.matches(identity)
    }
    pub(crate) fn archive_digest(&self) -> &[u8; 32] {
        &self.archive_digest
    }
    pub(crate) fn profile_digest(&self) -> &[u8; 32] {
        &self.profile_digest
    }
    pub(crate) fn books(&self) -> &[[u16; 4]] {
        &self.books
    }
    pub(crate) fn read_rows(&self, rows: &[u64; 16]) -> InputResult<[KarRowPacket; 16]> {
        let packets = self
            .archive
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?
            .read_rows(rows)
            .map_err(error)?;
        Ok(packets.map(|p| KarRowPacket {
            payload: *p.payload(),
            partition: p.partition(),
        }))
    }
}
fn error(error: KarError) -> InputBindingError {
    match error {
        KarError::Allocation => InputBindingError::Allocation,
        KarError::Io(_) => InputBindingError::Read,
        KarError::Range(_) => InputBindingError::Range,
        KarError::Format(_) | KarError::Integrity(_) | KarError::Profile(_) => {
            InputBindingError::Metadata
        }
    }
}

const NATIVE_DIGESTS: [[u8; 32]; 2] = [
    [
        76, 30, 178, 206, 180, 145, 94, 17, 146, 244, 243, 134, 2, 24, 151, 189, 229, 106, 151,
        244, 10, 11, 183, 139, 184, 100, 101, 224, 247, 210, 172, 163,
    ],
    [
        49, 107, 70, 243, 162, 219, 214, 140, 144, 15, 67, 19, 106, 185, 68, 159, 157, 204, 55, 37,
        223, 216, 199, 148, 132, 124, 32, 75, 193, 97, 225, 19,
    ],
];
