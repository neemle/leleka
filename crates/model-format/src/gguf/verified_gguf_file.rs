//! VerifiedGgufFile: opens a GGUF against its expected sha256 (with a verification stamp shortcut), keeps the
//! descriptor and strict index, and serves metadata snapshots, bounded tensor streams, owned reads and tensor hashes.

use super::{
    Digest, File, MetadataSnapshot, Path, QWEN4EXP_BINDING_KEYS, Result, Sha256, TensorIndex, TokenizerMetadata,
    VerifiedGgufFile, ensure_size, open_regular_file, parse_artifact_digest, read_file_span_into, read_index_file,
    read_metadata_snapshot, read_split_metadata_snapshot, sha256_pipelined, stream_file_span,
};
use crate::verify_stamp::VerifyPolicy;

/// `VerifiedGgufFile` as a `WeightSource` (private fields: the impl must live below `gguf`).
mod port;

impl VerifiedGgufFile {
    /// Verify `sha256:<64 hex digits>` and strictly index the same opened file; the whole file is hashed.
    /// The opened file's contents must remain stable until this handle is dropped.
    pub fn open(path: &Path, expected_digest: &str) -> Result<Self> {
        Self::open_with(path, expected_digest, &VerifyPolicy::default())
    }

    /// [`Self::open`], except that a verification stamp of `policy` for this very file in this very state stands in
    /// for the hash (and a full hash records one).
    pub fn open_with(path: &Path, expected_digest: &str, policy: &VerifyPolicy) -> Result<Self> {
        let expected = parse_artifact_digest(expected_digest)?;
        let (mut file, metadata) = open_regular_file(path)?;
        let size = metadata.len();
        let actual = verify_digest(&file, &metadata, (&expected, policy))?;
        let index = read_index_file(&mut file, size, true)?;
        ensure_size(&file, size, "GGUF source size changed during indexing")?;
        Ok(Self::admitted(file, index, actual))
    }

    /// A file on disk whose digest and index are checked.
    pub(super) fn admitted(file: File, index: TensorIndex, artifact_sha256: [u8; 32]) -> Self {
        Self { file, index, artifact_sha256, resident_source_id: None, writable_views: false }
    }

    /// A file this process generated and owns alone (an anonymous memory file): indexed strictly like any other;
    /// `identity` stands where a verified file's digest does and is not a hash of the contents.
    pub(crate) fn from_generated(mut file: File, identity: [u8; 32]) -> Result<Self> {
        let size = file.metadata()?.len();
        let index = read_index_file(&mut file, size, true)?;
        ensure_size(&file, size, "generated GGUF size changed during indexing")?;
        Ok(Self { file, index, artifact_sha256: identity, resident_source_id: None, writable_views: true })
    }

    pub fn index(&self) -> &TensorIndex {
        &self.index
    }

    /// A duplicate of the retained descriptor (same open file, not a path
    /// reopen) for positional reads. `pread` neither uses nor moves the shared
    /// cursor. The indexed size is observed first, as for every stream.
    pub fn duplicate_descriptor(&self) -> Result<File> {
        self.check_size()?;
        Ok(self.file.try_clone()?)
    }

    /// Digest verified when opening, not a promise of later source immutability.
    pub fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    /// Parse the bounded model/tokenizer metadata through the already verified
    /// descriptor. The path is never reopened and the indexed file size is
    /// checked on both sides of the snapshot.
    #[cfg(test)]
    pub(crate) fn metadata_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot =
            read_metadata_snapshot(&mut self.file, self.index.summary.file_size, Some(QWEN4EXP_BINDING_KEYS), true)?;
        self.check_size()?;
        Ok(snapshot)
    }

    /// Parse only split metadata for the model binder's early admission phase.
    /// Profile and tokenizer fields are skipped so their errors cannot precede
    /// rejection of an invalid shard split.
    pub(crate) fn split_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot = read_split_metadata_snapshot(&mut self.file, self.index.summary.file_size)?;
        self.check_size()?;
        Ok(snapshot)
    }

    /// Parse only Qwen profile fields, deferring tokenizer work so the model
    /// binder can preserve profile-before-tokenizer error precedence.
    pub(crate) fn profile_snapshot(&mut self) -> Result<MetadataSnapshot> {
        self.check_size()?;
        let snapshot =
            read_metadata_snapshot(&mut self.file, self.index.summary.file_size, Some(QWEN4EXP_BINDING_KEYS), false)?;
        self.check_size()?;
        Ok(snapshot)
    }

    pub(crate) fn tokenizer_snapshot(&mut self) -> Result<Option<TokenizerMetadata>> {
        self.check_size()?;
        let snapshot = read_metadata_snapshot(&mut self.file, self.index.summary.file_size, None, true)?;
        self.check_size()?;
        Ok(snapshot.tokenizer)
    }

    /// Stream an exact byte range within an indexed tensor through a buffer of
    /// at most 16 MiB. The consumer may return an I/O error to abort the stream.
    /// No pathname is reopened; all range checks precede the first callback.
    pub fn stream_tensor(
        &mut self,
        tensor_number: usize,
        offset: u64,
        bytes: u64,
        consume: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<()> {
        let absolute = self.absolute_span(tensor_number, offset, bytes)?;
        self.check_size()?;
        // Cached descriptor validation admits an empty span. Preserve both
        // same-FD size checks without moving the retained reader's cursor.
        if bytes != 0 {
            stream_file_span(&mut self.file, absolute, bytes, consume)?;
        }
        self.check_size()
    }

    /// Closed owned-span transport. The caller has fallibly allocated and
    /// initialized this exact final owner; no stream scratch or append copy.
    /// Same opened FD, indexed bounds and original pre/post size observations.
    pub(crate) fn read_tensor_owned(
        &mut self,
        tensor_number: usize,
        offset: u64,
        mut bytes: Box<[u8]>,
    ) -> Result<Box<[u8]>> {
        self.read_tensor_into(tensor_number, offset, &mut bytes)?;
        Ok(bytes)
    }
    /// `read_tensor_owned` into caller-owned storage (the huge-page bank buffers of `huge_pages`): the same
    /// FD, indexed bounds and pre/post size observations; every byte of `bytes` is written on success.
    pub(crate) fn read_tensor_into(&mut self, tensor_number: usize, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let length = u64::try_from(bytes.len())?;
        let absolute = self.absolute_span(tensor_number, offset, length)?;
        self.check_size()?;
        // Original empty stream does not seek or invoke a consumer.
        if length != 0 {
            read_file_span_into(&mut self.file, absolute, bytes)?;
        }
        self.check_size()?;
        Ok(())
    }

    /// Hash the complete indexed tensor without allocating its full payload.
    pub fn tensor_sha256(&mut self, tensor_number: usize) -> Result<[u8; 32]> {
        let bytes = self.index.tensors.get(tensor_number).ok_or("GGUF tensor index is out of bounds")?.bytes;
        let mut digest = Sha256::new();
        self.stream_tensor(tensor_number, 0, bytes, |chunk| {
            digest.update(chunk);
            Ok(())
        })?;
        Ok(digest.finalize().into())
    }

    pub(super) fn check_size(&self) -> Result<()> {
        ensure_size(&self.file, self.index.summary.file_size, "GGUF source size changed after verification")
    }

    /// The absolute file offset of `length` bytes at `offset` within an indexed tensor, after the bounds checks.
    fn absolute_span(&self, tensor_number: usize, offset: u64, length: u64) -> Result<u64> {
        let tensor = self.index.tensors.get(tensor_number).ok_or("GGUF tensor index is out of bounds")?;
        if tensor.bytes == 0 || offset.checked_add(length).is_none_or(|end| end > tensor.bytes) {
            return Err("GGUF tensor byte range is out of bounds".into());
        }
        let absolute = self
            .index
            .summary
            .data_start
            .checked_add(tensor.offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or("GGUF tensor offset overflow")?;
        if absolute.checked_add(length).is_none_or(|end| end > self.index.summary.file_size) {
            return Err("GGUF tensor exceeds indexed file".into());
        }
        Ok(absolute)
    }
}

/// Hash the whole file against `expected`, or trust a verification stamp for this very file in this very state.
fn verify_digest(
    file: &File,
    metadata: &std::fs::Metadata,
    (expected, policy): (&[u8; 32], &VerifyPolicy),
) -> Result<[u8; 32]> {
    let size = metadata.len();
    let identity = crate::verify_stamp::FileIdentity::of(metadata);
    let stamps = policy.stamps();
    // A stamp skips the hash only for this very file in this very state, keyed by the pinned digest.
    let trusted = matches!((stamps, identity.as_ref()), (Some(s), Some(id)) if s.trusts("gguf", expected, id));
    let actual: [u8; 32] = if trusted { *expected } else { sha256_pipelined(file, size)? };
    if actual != *expected {
        return Err("GGUF artifact SHA256 mismatch".into());
    }
    ensure_size(file, size, "GGUF source size changed during verification")?;
    if !trusted {
        record_stamp(file, stamps, identity, expected)?;
    }
    Ok(actual)
}

fn record_stamp(
    file: &File,
    stamps: Option<&crate::verify_stamp::VerifyStamps>,
    identity: Option<crate::verify_stamp::FileIdentity>,
    expected: &[u8; 32],
) -> Result<()> {
    if let (Some(stamps), Some(before)) = (stamps, identity)
        && crate::verify_stamp::FileIdentity::of(&file.metadata()?) == Some(before)
    {
        // Only a file that did not change while it was hashed can vouch for itself next time.
        let _ = stamps.record("gguf", expected, &before);
    }
    Ok(())
}
