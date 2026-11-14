//! Methods of `Context`: `mtp_dense_attend_f16`, `mtp_dense_attend_ring_f16`, `dense_plan`, `check_dense_buffer` and...
//! Functions: `dense_admission`, `dense_clear`, `ring_active`. Defines `DensePlan`.

use super::fixed_operands::{MtpDenseKv, MtpRingWindow};
use super::{
    Admission, Arguments, Asset, Backend, Context, DeviceBuffer, Error, Operation, Result, admission, combine, execute,
    ffi, owned_mtp_scratch, prepare_pair, qwen_ffi, ranges_layout,
};

/// The layouts and sealed assets of the dense MTP attention pair.
struct DensePlan {
    chunk_layout: qwen_ffi::Layout,
    merge_layout: qwen_ffi::Layout,
    chunk_asset: &'static Asset,
    merge_asset: &'static Asset,
}
fn dense_admission(operation: Operation, layout: qwen_ffi::Layout, asset: &Asset) -> Admission<'_> {
    Admission { operation, layout: Ok(layout), asset: Some(asset), epsilon: 0.0, in_place: false }
}
/// No earlier input may overlap `handle`, the span of `inputs[i]`.
fn dense_clear(handle: ffi::BufferHandle, inputs: &[&DeviceBuffer<'_>; 4], i: usize) -> Result<()> {
    for other in inputs.iter().take(i) {
        if handle.overlaps(inputs[i].bytes, other.handle.ok_or(Error::ContextPoisoned)?, other.bytes) {
            return Err(Error::OutputAliasesInput);
        }
    }
    Ok(())
}
/// The span a dense attention input uses: the active window of the K and V rings, the whole buffer otherwise.
fn ring_active(
    handle: ffi::BufferHandle,
    bytes: usize,
    i: usize,
    (offset, chunk_layout): (usize, &qwen_ffi::Layout),
) -> Result<ffi::BufferHandle> {
    if i == 1 || i == 2 { handle.checked_subspan(bytes, offset, chunk_layout.bytes[i]) } else { Ok(handle) }
}
impl Context<'_> {
    /// Closed causal dense MTP attention, FP16 cell-major K/V in ascending
    /// window order. Position determines width; scratch and launch dimensions
    /// are internal. Completion is distinct from producer finite publication.
    pub fn mtp_dense_attend_f16(
        &self,
        query: &DeviceBuffer<'_>,
        kv: MtpDenseKv<'_, '_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let MtpDenseKv { keys, values } = kv;
        let plan = self.dense_plan(position)?;
        let (chunk, merge) = (&plan.chunk_layout, &plan.merge_layout);
        let expected = [chunk.bytes[0], chunk.bytes[1], chunk.bytes[2], merge.bytes[3]];
        self.check_dense_inputs(&[query, keys, values, &*output], expected)?;
        self.with_dense_scratch(&plan, |acc, max, sum| {
            let request = dense_admission(Operation::MtpDenseChunk, plan.chunk_layout, plan.chunk_asset);
            let (_, _, ch) = admission(self, &[query, keys, values, acc, max, sum], request)?;
            self.dense_launch(&plan, ch, [acc, max, sum], &*output)
        })
    }

    // Private transport-only adapter; original public attention remains exact.
    pub(in super::super::super) fn mtp_dense_attend_ring_f16(
        &self,
        query: &DeviceBuffer<'_>,
        kv: MtpDenseKv<'_, '_>,
        output: &mut DeviceBuffer<'_>,
        window: MtpRingWindow,
    ) -> Result<()> {
        let MtpDenseKv { keys, values } = kv;
        let MtpRingWindow { position, offset } = window;
        let plan = self.dense_plan(position)?;
        // Full allocations are owned by the opaque ring. Only checked active
        // chronological spans enter the unchanged chunk/merge ABI.
        let ring = super::super::super::mtp_dense_kv::HALF_RING_BYTES;
        let expected = [plan.chunk_layout.bytes[0], ring, ring, plan.merge_layout.bytes[3]];
        let active =
            self.check_ring_inputs(&[query, keys, values, &*output], expected, (offset, &plan.chunk_layout))?;
        self.with_dense_scratch(&plan, |acc, max, sum| {
            let mut ch = [active[0]; 9];
            ch[..6].copy_from_slice(&[
                active[0],
                active[1],
                active[2],
                acc.handle.ok_or(Error::ContextPoisoned)?,
                max.handle.ok_or(Error::ContextPoisoned)?,
                sum.handle.ok_or(Error::ContextPoisoned)?,
            ]);
            ranges_layout(Operation::MtpDenseChunk, plan.chunk_layout, ch, plan.chunk_layout.bytes, false)?;
            self.dense_launch(&plan, ch, [acc, max, sum], &*output)
        })
    }
    /// The layouts and sealed assets of the pair, once the context is live.
    fn dense_plan(&self, position: u32) -> Result<DensePlan> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset = qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset = qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        Ok(DensePlan { chunk_layout, merge_layout, chunk_asset, merge_asset })
    }
    /// The buffer belongs to this context and has the exact size.
    fn check_dense_buffer(&self, buffer: &DeviceBuffer<'_>, expected: usize) -> Result<()> {
        if !std::ptr::eq(self, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != expected {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn check_dense_inputs(&self, inputs: &[&DeviceBuffer<'_>; 4], expected: [usize; 4]) -> Result<()> {
        for (i, buffer) in inputs.iter().enumerate() {
            self.check_dense_buffer(buffer, expected[i])?;
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle
                .validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })
                .map_err(|_| Error::InvalidQwenShape)?;
            dense_clear(handle, inputs, i)?;
        }
        Ok(())
    }
    /// The same checks for the ring: the active spans of K and V are returned in place of the whole rings.
    fn check_ring_inputs(
        &self,
        inputs: &[&DeviceBuffer<'_>; 4],
        expected: [usize; 4],
        (offset, chunk_layout): (usize, &qwen_ffi::Layout),
    ) -> Result<[ffi::BufferHandle; 4]> {
        let mut active = [inputs[0].handle.ok_or(Error::ContextPoisoned)?; 4];
        for (i, buffer) in inputs.iter().enumerate() {
            self.check_dense_buffer(buffer, expected[i])?;
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })?;
            dense_clear(handle, inputs, i)?;
            active[i] = ring_active(handle, buffer.bytes, i, (offset, chunk_layout))?;
        }
        Ok(active)
    }
    /// Run `launch` with the accumulator, maximum and sum scratch of the pair.
    fn with_dense_scratch(
        &self,
        plan: &DensePlan,
        launch: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<()> {
        let bytes = &plan.chunk_layout.bytes;
        let scratch =
            bytes[3..6].iter().try_fold(256usize, |sum, size| sum.checked_add(*size)).ok_or(Error::InvalidQwenShape)?;
        if self.allocated.get().checked_add(scratch).is_none_or(|n| n > self.budget) {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(self, [bytes[3], bytes[4], bytes[5], 256])?;
        let result = launch(&acc, &max, &sum);
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }
    /// Admit the merge, then run the chunk and merge launches.
    fn dense_launch(
        &self,
        plan: &DensePlan,
        ch: [ffi::BufferHandle; 9],
        scratch: [&DeviceBuffer<'_>; 3],
        output: &DeviceBuffer<'_>,
    ) -> Result<()> {
        let request = dense_admission(Operation::MtpDenseMerge, plan.merge_layout, plan.merge_asset);
        let (merge, ml, mh) = admission(self, &[scratch[0], scratch[1], scratch[2], output], request)?;
        prepare_pair(self, &self.qwen_kernels, [plan.chunk_asset, merge])
            .and_then(|()| {
                execute(
                    self,
                    &self.qwen_kernels,
                    plan.chunk_asset,
                    Arguments::with_layout(Operation::MtpDenseChunk, plan.chunk_layout, ch, 0.0),
                )
            })
            .and_then(|()| {
                execute(self, &self.qwen_kernels, merge, Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0))
            })
    }
}
