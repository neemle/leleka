//! Asynchronous host-to-device copies of the GPU schedule (single, grouped or one cuMemcpyBatchAsync) and the stream
//! writes or host callbacks that raise a ring flag after the copies, with fallback once the driver refuses a call.

use super::{Api, BatchAttributes, CopyBatch, Error, Handle, Raise, Result, check, raise_after_copies};

impl Api {
    /// `cudaMemcpyAsync(H2D)` of `fetch_dma`. The caller keeps `src` (a registered bank) and `dst` alive
    /// until the stream's fence.
    pub(crate) fn copy_h2d(&self, dst: u64, src: &[u8], s: usize) -> Result<()> {
        // SAFETY: `dst` is a validated device range; `src` is a registered bank slice the caller keeps alive and
        // registered until this stream's next fence (documented contract of `enqueue_copy_h2d`).
        check("cuMemcpyHtoDAsync_v2", unsafe { (self.copy_h2d)(dst, src.as_ptr().cast(), src.len(), s as Handle) })
    }
    /// Every `(destination, source)` piece of a group in stream order: one `cuMemcpyBatchAsync` when `batch` and the
    /// driver has it, else one `cuMemcpyHtoDAsync` per piece. The caller keeps every source (a registered bank) and
    /// destination alive until the stream's fence.
    pub(crate) fn copy_h2d_many(&self, pieces: &[(u64, &[u8])], s: usize, batch: bool) -> Result<()> {
        if let (true, Some(f), false) =
            (batch, self.copy_batch, self.batch_refused.load(std::sync::atomic::Ordering::Relaxed))
        {
            if self.copy_h2d_batched(f, pieces, s) {
                return Ok(());
            }
            // refused (not supported here, or an argument it does not take): never again; the plain calls below
            // enqueue every piece (a piece the refused call may have queued is copied again with the same bytes)
            self.batch_refused.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for (dst, src) in pieces {
            self.copy_h2d(*dst, src, s)?;
        }
        Ok(())
    }
    /// One `cuMemcpyBatchAsync` of every piece; whether the driver took it.
    fn copy_h2d_batched(&self, f: CopyBatch, pieces: &[(u64, &[u8])], s: usize) -> bool {
        let mut dsts: Vec<u64> = pieces.iter().map(|p| p.0).collect();
        let mut srcs: Vec<u64> = pieces.iter().map(|p| p.1.as_ptr() as u64).collect();
        let mut sizes: Vec<usize> = pieces.iter().map(|p| p.1.len()).collect();
        // srcAccessOrder STREAM (1): the registered bank stays valid until the stream's fence
        let mut attr = BatchAttributes { src_access_order: 1, src_loc: [0, 0], dst_loc: [0, 0], flags: 0 };
        let mut index = 0usize;
        // SAFETY: `dsts/srcs/sizes/attr/index` are locals alive across the call and consumed by the driver during it
        // (CUDA copies the descriptor arrays); `count`/`numAttrs` match; the source bytes stay retained by the caller
        // until the stream fence (srcAccessOrder STREAM).
        let code = unsafe {
            f(
                dsts.as_mut_ptr(),
                srcs.as_mut_ptr(),
                sizes.as_mut_ptr(),
                pieces.len(),
                &mut attr,
                &mut index,
                1,
                s as Handle,
            )
        };
        code == 0
    }
    pub(crate) fn can_write_u32(&self) -> bool {
        self.write_value.is_some()
    }
    /// `cuStreamWriteValue32` of a device-visible mapped host word after every earlier operation of the stream
    /// (no host callback thread). `MissingSymbol` when the driver lacks the call.
    pub(crate) fn write_u32_after(&self, s: usize, device_address: u64, value: u32) -> Result<()> {
        let f = self.write_value.ok_or(Error::MissingSymbol("cuStreamWriteValue32_v2"))?;
        // SAFETY: `device_address` is the device alias of a live 4-byte mapped host word the caller keeps allocated
        // past this stream's fence.
        check("cuStreamWriteValue32_v2", unsafe { f(s as Handle, device_address, value, 0) })
    }
    /// Flag B after the copies: a stream write of the device alias when the driver takes it, else (or after one
    /// refusal) the host callback raising the mapped host word.
    pub(crate) fn raise_flag_after(&self, s: usize, host_word: usize, device_address: u64, value: u32) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        if let (Some(f), false, true) = (
            self.write_value,
            self.write_refused.load(Relaxed),
            device_address != 0 && device_address.is_multiple_of(4),
        ) {
            // SAFETY: as `write_u32_after`; the alias is non-null and 4-byte aligned (checked in the condition).
            if unsafe { f(s as Handle, device_address, value, 0) } == 0 {
                return Ok(());
            }
            self.write_refused.store(true, Relaxed);
        }
        self.raise_u32_after(s, host_word, value)
    }
    /// `cudaLaunchHostFunc(raise_flag)` of `fetch_dma`: `word` rises to at least `value` once every earlier
    /// operation of the stream completed. `word` must be a live 4-byte-aligned mapped host word.
    pub(crate) fn raise_u32_after(&self, s: usize, word: usize, value: u32) -> Result<()> {
        if word == 0 || !word.is_multiple_of(4) {
            return Err(Error::InvalidSize);
        }
        let data = Box::into_raw(Box::new(Raise { word, value }));
        // SAFETY: `data` is a leaked `Box<Raise>` owned by the callback from here on (reclaimed there, or below if the
        // launch is refused);
        // `word` is a live 4-byte-aligned mapped host word whose owner synchronizes the Context before freeing it.
        let launched =
            check("cuLaunchHostFunc", unsafe { (self.host_fn)(s as Handle, raise_after_copies, data.cast()) });
        if launched.is_err() {
            // SAFETY: the driver refused the launch, so the callback will never take this Box.
            drop(unsafe { Box::from_raw(data) });
        }
        launched
    }
}
