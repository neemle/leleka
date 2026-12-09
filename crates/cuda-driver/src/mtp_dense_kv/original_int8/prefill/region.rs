//! The scratch Region of the MTP prefill: carves one device buffer into 20 aligned per-row roles for a row batch
//! and hands out bounds-checked sub-handles; also the Context entry point original_mtp_prefill.

use super::{BufferHandle, Context, DraftShape, Error, OriginalMtpPrefill, Region, Result, aligned, q8_bytes};

impl Region {
    pub(super) fn new(base: BufferHandle, bytes: usize, rows: (usize, usize), shape: &DraftShape) -> Result<Option<Self>> {
        let (n, r0) = rows;
        let per = Self::per_row(shape)?;
        let b = (n - r0).min((bytes / per) & !63);
        if b < 64 {
            return Ok(None);
        }
        let mut end: usize = 0;
        let mut roles = [(0, 0); 20];
        for (i, len) in Self::widths(b, shape)?.into_iter().enumerate() {
            roles[i] = (end, len);
            end = end.checked_add(aligned(len)?).ok_or(Error::InvalidSize)?;
        }
        if end > bytes {
            return Ok(None);
        }
        base.validate_projection_extent(bytes, 256)?;
        Ok(Some(Self { base, bytes, b, roles }))
    }
    fn per_row(shape: &DraftShape) -> Result<usize> {
        // Literal Original per_row (including fixed128-block tail in q8_bytes(4,N)).
        let (n, hw, lr, kv) = (shape.n, shape.hc_width(), shape.hc_lr, shape.kv_width());
        Ok(4 * (2 * n + 4 * hw + lr + 4 + n + 2 * kv + 1)
            + 2 * (n + 2 * hw + lr + n)
            + 64
            + q8_bytes(4, n)?
            + 4 * 4)
    }
    /// The byte extents of the 20 roles of a batch of `b` rows: f32 and bf16 rows of the embedding width and of the
    /// hyper-connection width, the low-rank rows, the K and V rows, and the token, quantized and bound words.
    fn widths(b: usize, shape: &DraftShape) -> Result<[usize; 20]> {
        let (n, hw, lr, kv) = (shape.n, shape.hc_width(), shape.hc_lr, shape.kv_width());
        Ok([
            b * 4 * n,
            b * 4 * n,
            b * 2 * n,
            b * 4 * hw,
            b * 4 * hw,
            b * 4 * hw,
            b * 4 * hw,
            b * 2 * hw,
            b * 2 * hw,
            b * 4 * lr,
            b * 2 * lr,
            b * 16,
            b * 4 * n,
            b * 2 * n,
            b * 4 * kv,
            b * 4 * kv,
            b * 4,
            q8_bytes(b * 4, n)?,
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
