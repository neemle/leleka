//! A verified GGUF shard as a `WeightSource`: positional reads of the very descriptor that was verified, so the
//! shard is read from the file it was hashed from, never from a path reopened.
use super::super::*;
use crate::weight_source::{
    BackingKind, Region, Verification, WeightError, WeightIdentity, WeightSource, bounded,
};
use std::ops::Range;

impl WeightSource for VerifiedGgufFile {
    /// `FullPass` here means "matched its pinned digest at open", by hashing or by a current verification stamp.
    fn identity(&self) -> WeightIdentity {
        WeightIdentity {
            sha256: self.artifact_sha256,
            bytes: self.index.summary.file_size,
            verification: Verification::FullPass,
            backing: BackingKind::File,
        }
    }

    fn region(&self, range: Range<u64>) -> std::result::Result<Region<'_>, WeightError> {
        bounded(&range, self.index.summary.file_size)?;
        Ok(Region::Positional {
            file: &self.file,
            offset: range.start,
            len: range.end - range.start,
        })
    }

    fn live_len(&self) -> std::result::Result<u64, WeightError> {
        Ok(self.file.metadata()?.len())
    }
}
