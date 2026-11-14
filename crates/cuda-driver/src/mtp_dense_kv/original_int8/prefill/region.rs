//! The scratch Region of the MTP prefill: carves one device buffer into 20 aligned per-row roles for a row batch
//! and hands out bounds-checked sub-handles; also the Context entry point original_mtp_prefill.

use super::{BufferHandle, Context, Error, OriginalMtpPrefill, Region, Result, aligned, q8_bytes};

impl Region {
    pub(super) fn new(base: BufferHandle, bytes: usize, n: usize, r0: usize) -> Result<Option<Self>> {
        let per = Self::per_row()?;
        let b = (n - r0).min((bytes / per) & !63);
        if b < 64 {
            return Ok(None);
        }
        let mut end: usize = 0;
        let mut roles = [(0, 0); 20];
        for (i, len) in Self::widths(b)?.into_iter().enumerate() {
            roles[i] = (end, len);
            end = end.checked_add(aligned(len)?).ok_or(Error::InvalidSize)?;
        }
        if end > bytes {
            return Ok(None);
        }
        base.validate_projection_extent(bytes, 256)?;
        Ok(Some(Self { base, bytes, b, roles }))
    }
    fn per_row() -> Result<usize> {
        // Literal Original per_row (including fixed128-block tail in q8_bytes(4,N)).
        Ok(4 * (2 * 2560 + 4 * 10240 + 320 + 4 + 2560 + 2 * 512 + 1)
            + 2 * (2560 + 2 * 10240 + 320 + 2560)
            + 64
            + q8_bytes(4)?
            + 4 * 4)
    }
    fn widths(b: usize) -> Result<[usize; 20]> {
        Ok([
            b * 10240,
            b * 10240,
            b * 5120,
            b * 40960,
            b * 40960,
            b * 40960,
            b * 40960,
            b * 20480,
            b * 20480,
            b * 1280,
            b * 640,
            b * 16,
            b * 10240,
            b * 5120,
            b * 2048,
            b * 2048,
            b * 4,
            q8_bytes(b * 4)?,
            b * 16,
            16,
        ])
    }
    pub(super) fn handle(&self, i: usize, len: usize) -> Result<BufferHandle> {
        let (offset, extent) = self.roles.get(i).copied().ok_or(Error::InvalidSize)?;
        if len == 0 || len > extent {
            return Err(Error::InvalidSize);
        }
        self.base.checked_subspan(self.bytes, offset, len)
    }
    pub(super) fn address(&self, i: usize, len: usize) -> Result<u64> {
        Ok(self.handle(i, len)?.qwen_address())
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_mtp_prefill(&'ctx self) -> Result<OriginalMtpPrefill<'ctx>> {
        OriginalMtpPrefill::new(self)
    }
}
