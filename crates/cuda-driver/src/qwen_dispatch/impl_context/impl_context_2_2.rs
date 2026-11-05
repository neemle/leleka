//! Moved out of the parent module by STRA-338: impl Context (2).

#[allow(unused_imports)]
use super::*;



impl Context<'_> {

    /// Closed causal dense MTP attention, FP16 cell-major K/V in ascending
    /// window order. Position determines width; scratch and launch dimensions
    /// are internal. Completion is distinct from producer finite publication.
    pub fn mtp_dense_attend_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            chunk_layout.bytes[1],
            chunk_layout.bytes[2],
            merge_layout.bytes[3],
        ];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle
                .validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })
                .map_err(|_| Error::InvalidQwenShape)?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let (chunk, cl, ch) = admission(
                self,
                &[query, keys, values, &acc, &max, &sum],
                Admission {
                    operation: Operation::MtpDenseChunk,
                    layout: Ok(chunk_layout),
                    asset: Some(chunk_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }

    // Private transport-only adapter; original public attention remains exact.
    pub(in super::super::super) fn mtp_dense_attend_ring_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
        offset: usize,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        // Full allocations are owned by the opaque ring. Only checked active
        // chronological spans enter the unchanged chunk/merge ABI.
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            super::super::super::mtp_dense_kv::HALF_RING_BYTES,
            super::super::super::mtp_dense_kv::HALF_RING_BYTES,
            merge_layout.bytes[3],
        ];
        let mut active = [query.handle.ok_or(Error::ContextPoisoned)?; 4];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            active[i] = if i == 1 || i == 2 {
                handle.checked_subspan(buffer.bytes, offset, chunk_layout.bytes[i])?
            } else {
                handle
            };
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let chunk = chunk_asset;
            let cl = chunk_layout;
            let mut ch = [active[0]; 9];
            ch[..6].copy_from_slice(&[
                active[0],
                active[1],
                active[2],
                acc.handle.ok_or(Error::ContextPoisoned)?,
                max.handle.ok_or(Error::ContextPoisoned)?,
                sum.handle.ok_or(Error::ContextPoisoned)?,
            ]);
            ranges_layout(Operation::MtpDenseChunk, cl, ch, cl.bytes, false)?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }
}
