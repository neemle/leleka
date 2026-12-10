//! The reads of the MTP weights: dense rows, expert rows and the binding identity check.

use super::{
    BindingIdentity, InputBindingError, InputResult, MAX_ROWS, ModelBinding, MtpExpertRef, MtpIndex, MtpKind, MtpRole,
    MtpRows, MtpWeights, Path, backing, dense_of, pack_of, read_exact_range, read_expert_rows, row_range,
    rt_dense_roles, validate_numeric,
};

impl MtpWeights {
    /// Operator-only fixed profile: the pinned pack of the model the binding serves. The copy owns an unnamed
    /// read-only inode for its full lifetime. This trusted-owner contract is not an OS/root seal.
    pub(crate) fn load_pinned(binding: &ModelBinding, source: &Path, owner_root: &Path) -> InputResult<Self> {
        let pack = pack_of(binding.serving().draft_shape())?;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            let mut index = backing::freeze_file(source, owner_root, pack.files[0])?;
            let text = read_exact_range(&index, 0, pack.index_bytes() as usize)?;
            MtpIndex::inspect(pack, &text)?;
            // Do not publish any owner until every consumed file verifies.
            let dense = backing::freeze_file(source, owner_root, pack.files[1])?;
            let experts = backing::freeze_file(source, owner_root, pack.files[2])?;
            // Keep the exact verified index FD, not a reopened path.
            use std::io::{Seek, SeekFrom};
            index.seek(SeekFrom::Start(0)).map_err(|_| InputBindingError::Read)?;
            Ok(Self { identity: binding.identity(), pack, _index: index, dense, experts })
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (binding, source, owner_root, pack);
            Err(InputBindingError::UnsupportedKind)
        }
    }
    /// The SHA-256 digests that name this pack.
    pub(crate) fn pack_digests(&self) -> [&'static str; 3] {
        self.pack.files.map(|(_, _, digest)| digest)
    }
    /// `dense.bin` length of the pinned pack.
    pub(crate) fn dense_file_bytes(&self) -> u64 {
        self.pack.dense_bytes()
    }
    /// `experts.bin` length of the pinned pack.
    pub(crate) fn expert_file_bytes(&self) -> u64 {
        self.pack.expert_bytes()
    }
    pub(crate) fn validate_binding(&self, binding: &ModelBinding) -> InputResult<()> {
        validate_identity(&self.identity, &binding.identity())
    }
    pub(crate) fn validate_sources(&self, binding: &ModelBinding) -> InputResult<()> {
        self.validate_binding(binding)?;
        if self.dense.metadata().map_err(|_| InputBindingError::Read)?.len() != self.pack.dense_bytes()
            || self.experts.metadata().map_err(|_| InputBindingError::Read)?.len() != self.pack.expert_bytes()
        {
            return Err(InputBindingError::Read);
        }
        Ok(())
    }
    pub(crate) fn dense_roles(&self, binding: &ModelBinding) -> InputResult<Vec<MtpRole>> {
        self.validate_sources(binding)?;
        Ok(rt_dense_roles())
    }
    pub(crate) fn dense_complete(&self, binding: &ModelBinding, role: MtpRole) -> InputResult<MtpRows> {
        self.validate_sources(binding)?;
        let d = dense_of(self.pack, role).ok_or(InputBindingError::UnsupportedKind)?;
        let size = usize::try_from(d.bytes).map_err(|_| InputBindingError::Range)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| InputBindingError::Allocation)?;
        for first in (0..d.rows).step_by(MAX_ROWS) {
            let rows = self.dense_rows(binding, role, first, (d.rows - first).min(MAX_ROWS))?;
            if data.len().checked_add(rows.bytes().len()).is_none_or(|v| v > size) {
                return Err(InputBindingError::Range);
            }
            data.extend_from_slice(rows.bytes());
        }
        if data.len() != size {
            return Err(InputBindingError::Read);
        }
        self.validate_sources(binding)?;
        Ok(MtpRows { kind: d.kind, rows: d.rows, columns: d.columns, bytes: data })
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn expert_bank(&self, binding: &ModelBinding) -> InputResult<Vec<u8>> {
        self.validate_sources(binding)?;
        let size = usize::try_from(self.pack.expert_bytes()).map_err(|_| InputBindingError::Range)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| InputBindingError::Allocation)?;
        data.resize(size, 0);
        self.read_expert_chunks(&mut data)?;
        check_expert_scales(&data, self.pack.shape.expert_blob_bytes(), self.pack.shape.expert_scales_at())?;
        self.validate_sources(binding)?;
        Ok(data)
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn read_expert_chunks(&self, data: &mut [u8]) -> InputResult<()> {
        // Immutable same-FD owner was fully SHA-verified before MtpWeights.
        // Bounded reads, no pathname reopen or weight representation changes.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::FileExt;
            for (i, chunk) in data.chunks_mut(8 * 1024 * 1024).enumerate() {
                self.experts.read_exact_at(chunk, (i * 8 * 1024 * 1024) as u64).map_err(|_| InputBindingError::Read)?;
            }
        }
        #[cfg(target_os = "windows")]
        {
            for (i, chunk) in data.chunks_mut(8 * 1024 * 1024).enumerate() {
                backing::read_exact_at(&self.experts, chunk, (i * 8 * 1024 * 1024) as u64)
                    .map_err(|_| InputBindingError::Read)?;
            }
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn expert_bank(&self, _binding: &ModelBinding) -> InputResult<Vec<u8>> {
        Err(InputBindingError::UnsupportedKind)
    }
    pub(crate) fn dense_shape(&self, binding: &ModelBinding, role: MtpRole) -> InputResult<(MtpKind, usize, usize)> {
        self.validate_binding(binding)?;
        let d = dense_of(self.pack, role).ok_or(InputBindingError::UnsupportedKind)?;
        Ok((d.kind, d.rows, d.columns))
    }
    pub(crate) fn dense_rows(
        &self,
        binding: &ModelBinding,
        role: MtpRole,
        first: usize,
        count: usize,
    ) -> InputResult<MtpRows> {
        self.validate_binding(binding)?;
        let d = dense_of(self.pack, role).ok_or(InputBindingError::UnsupportedKind)?;
        let row = dense_row_bytes(d.kind, d.columns)?;
        let (relative, bytes) = row_range(d.rows, row, first, count)?;
        let offset = d.offset.checked_add(relative).ok_or(InputBindingError::Range)?;
        let data = read_exact_range(&self.dense, offset, bytes)?;
        validate_numeric(d.kind, &data)?;
        Ok(MtpRows { kind: d.kind, rows: count, columns: d.columns, bytes: data })
    }
    pub(crate) fn expert_rows(
        &self,
        binding: &ModelBinding,
        which: MtpExpertRef,
        first: usize,
        count: usize,
    ) -> InputResult<MtpRows> {
        self.validate_binding(binding)?;
        read_expert_rows(&self.experts, &self.pack.shape, which, first, count)
    }
}
pub(super) fn validate_identity(expected: &BindingIdentity, actual: &BindingIdentity) -> InputResult<()> {
    if expected.matches(actual) { Ok(()) } else { Err(InputBindingError::Metadata) }
}
/// Every blob's scale plane, from `scales_at` to its end, must hold finite halves.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn check_expert_scales(data: &[u8], blob_bytes: usize, scales_at: usize) -> InputResult<()> {
    for blob in data.chunks_exact(blob_bytes) {
        // These are all original used weight scales; the Q8 activation
        // half header (which may legitimately overflow) is not this bank.
        if blob[scales_at..].as_chunks::<2>().0.iter().any(|v| u16::from_le_bytes(*v) & 0x7c00 == 0x7c00) {
            return Err(InputBindingError::NonFinite);
        }
    }
    Ok(())
}
/// The byte width of one dense row of `columns` values.
fn dense_row_bytes(kind: MtpKind, columns: usize) -> InputResult<usize> {
    match kind {
        MtpKind::Q8_0 => columns.checked_div(32).and_then(|n| n.checked_mul(34)),
        MtpKind::Bf16 => columns.checked_mul(2),
        MtpKind::F32 => columns.checked_mul(4),
        MtpKind::Q2_0 => None,
    }
    .ok_or(InputBindingError::Range)
}
