//! Closed grouped native SwiGLU/Down20/42; each column retains scalar arithmetic.
use super::{
    Context, DeviceBuffer, Error, FixedKernel, FixedOperation, NativeWeights, ProjectionKind, ProjectionSpec, Result,
    RoutedFormat, combine, ffi, projection_ranges, projection_shape,
};
type NativeDownCopyHandles = (ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle);
/// The number of columns and the routed format of one grouped Down projection.
#[derive(Clone, Copy)]
pub struct DownColumns {
    pub total: usize,
    pub format: RoutedFormat,
}
/// The completed Down output a slot copy reads from: the buffer and its admitted handle.
#[derive(Clone, Copy)]
struct DownSource<'a, 'b> {
    buffer: &'a DeviceBuffer<'b>,
    handle: ffi::BufferHandle,
}
/// The device scratch of the grouped Down quantization: the Q8 image and the status word.
#[derive(Clone, Copy)]
struct QuantScratch {
    q8: ffi::BufferHandle,
    flag: ffi::BufferHandle,
}
impl Context<'_> {
    /// Closed byte transport from completed native Down columns to whole
    /// disjoint ten-slot packets. Runtime owns the finite/route publication.
    pub fn copy_routed_down_columns_to_slots(
        &self,
        source: &DeviceBuffer<'_>,
        total: usize,
        copies: &mut [(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<()> {
        self.grouped_buffers(&[source])?;
        if !(1..=64).contains(&total) || source.bytes != total * 10240 || copies.len() != total {
            return Err(Error::InvalidProjectionShape);
        }
        let source_handle = source.handle.ok_or(Error::ContextPoisoned)?;
        let handles = self.admit_down_slot_copies(source, source_handle, total, copies)?;
        // Every real owner and mapping is admitted before the first copy.
        self.run_down_slot_copies(&handles)
    }
    fn admit_down_slot_copies(
        &self,
        source: &DeviceBuffer<'_>,
        source_handle: ffi::BufferHandle,
        total: usize,
        copies: &[(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<Vec<NativeDownCopyHandles>> {
        let mut handles: Vec<NativeDownCopyHandles> = Vec::new();
        handles.try_reserve_exact(total).map_err(|_| Error::HostAllocation)?;
        for (index, (column, destination, slot)) in copies.iter().enumerate() {
            let entry = self.admit_down_slot_copy(
                DownSource { buffer: source, handle: source_handle },
                &handles,
                (index, total),
                (*column, destination, *slot),
            )?;
            handles.push(entry);
        }
        Ok(handles)
    }
    fn admit_down_slot_copy(
        &self,
        source: DownSource<'_, '_>,
        handles: &[NativeDownCopyHandles],
        (index, total): (usize, usize),
        (column, destination, slot): (u32, &DeviceBuffer<'_>, u32),
    ) -> Result<NativeDownCopyHandles> {
        let DownSource { buffer: source, handle: source_handle } = source;
        if column as usize != index || slot >= 10 || destination.bytes != 102400 {
            return Err(Error::InvalidProjectionShape);
        }
        self.grouped_buffers(&[destination])?;
        let target = destination.handle.ok_or(Error::ContextPoisoned)?;
        if source_handle.overlaps(source.bytes, target, 102400)
            || handles.iter().any(|(whole, _, _)| whole.overlaps(102400, target, 102400))
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok((target, target.moe_down_slot(slot)?, source_handle.moe_group_down_column(total, index)?))
    }
    fn run_down_slot_copies(&self, handles: &[NativeDownCopyHandles]) -> Result<()> {
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let mut copy = Ok(());
        for (_, target, source) in handles {
            copy = self.driver.api.copy_moe_down(*target, *source);
            if copy.is_err() {
                break;
            }
        }
        // Always drain and restore, including failed copies; original primary
        // copy -> synchronize -> restore ordering and uncertainty poisoning.
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }
    fn grouped_buffers(&self, buffers: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for buffer in buffers {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            buffer.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(buffer.bytes, 4)?;
        }
        Ok(())
    }
    /// One 5×T CUDA launch; exactly the original per-column native SwiGLU.
    pub fn moe_swiglu_columns(
        &self,
        gate: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        total: usize,
    ) -> Result<()> {
        self.grouped_buffers(&[gate, up, output])?;
        if !(1..=64).contains(&total) || [gate.bytes, up.bytes, output.bytes] != [total * 2560; 3] {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = [gate.handle.unwrap(), up.handle.unwrap(), output.handle.unwrap()];
        if handles[2].overlaps(output.bytes, handles[0], gate.bytes)
            || handles[2].overlaps(output.bytes, handles[1], up.bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        let kernel = {
            let guard = self.enter()?;
            let result = self.fixed_kernel(FixedOperation::GroupedSwiglu);
            combine(result, guard.finish())?
        };
        let mut arguments = ffi::ProjectionArguments::new(handles[0], handles[1], handles[2], 640, 640);
        let guard = self.enter()?;
        let result = self.driver.api.launch_grouped_swiglu(kernel.function, 5, total as u32, &mut arguments);
        self.complete_launch(result, arguments, guard)
    }
    /// Fresh original Q8_1 for every contiguous 640-value hidden column; one
    /// original-lane Down projection launch for all columns using one weight.
    pub fn project_routed_down_columns(
        &self,
        weights: &DeviceBuffer<'_>,
        hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        columns: DownColumns,
    ) -> Result<()> {
        self.project_routed_down_columns_weight(NativeWeights::Raw(weights), hidden, output, columns)
    }
    pub(super) fn project_routed_down_columns_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        columns: DownColumns,
    ) -> Result<()> {
        let DownColumns { total, format } = columns;
        let weights = weight_owner.buffer()?;
        self.grouped_buffers(&[weights, hidden, output])?;
        let operation = match format {
            RoutedFormat::IQ4_NL => FixedOperation::GroupedDownIq4,
            RoutedFormat::Q2_0 => FixedOperation::GroupedDownQ2,
            _ => return Err(Error::UnsupportedProjection),
        };
        let handles = Self::admit_grouped_down(&weight_owner, [weights, hidden, output], total, format)?;
        let plan = GroupedDownPlan { operation, handles, bytes: [weights.bytes, hidden.bytes, output.bytes], total };
        let scratch_bytes = total * 720;
        if self.allocated.get().checked_add(scratch_bytes + 4).is_none_or(|v| v > self.budget) {
            return Err(Error::BudgetExceeded);
        }
        let (scratch, mut status) = self.allocate_grouped_down_temporaries(scratch_bytes)?;
        let result = self.run_grouped_down(&plan, &scratch, &mut status);
        self.release_quantized_temporaries(result, scratch, status)
    }
    fn admit_grouped_down(
        weight_owner: &NativeWeights<'_, '_>,
        [weights, hidden, output]: [&DeviceBuffer<'_>; 3],
        total: usize,
        format: RoutedFormat,
    ) -> Result<[ffi::BufferHandle; 3]> {
        let shape =
            projection_shape(ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 2560, columns: 640 })?;
        weight_owner.validate(
            ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 2560, columns: 640 },
            shape.weight_bytes,
        )?;
        if !(1..=64).contains(&total) || hidden.bytes != total * 2560 || output.bytes != total * 10240 {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = [weights.handle.unwrap(), hidden.handle.unwrap(), output.handle.unwrap()];
        projection_ranges(ProjectionKind::Routed(format), &shape, handles)?;
        // projection_ranges checks one-column overlap; require full grouped extents.
        if handles[2].overlaps(output.bytes, handles[0], weights.bytes)
            || handles[2].overlaps(output.bytes, handles[1], hidden.bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok(handles)
    }
    fn allocate_grouped_down_temporaries(&self, scratch_bytes: usize) -> Result<(DeviceBuffer<'_>, DeviceBuffer<'_>)> {
        let scratch = self.allocate(scratch_bytes)?;
        let status = match self.allocate(4) {
            Ok(value) => value,
            Err(error) => {
                if self.poisoned.get() {
                    std::mem::forget(scratch);
                    return Err(error);
                }
                return combine(Err(error), scratch.release());
            }
        };
        Ok((scratch, status))
    }
    fn run_grouped_down(
        &self,
        plan: &GroupedDownPlan,
        scratch: &DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let scratch_bytes = plan.total * 720;
        let q8 = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let flag = status.handle.ok_or(Error::ContextPoisoned)?;
        q8.validate_projection_extent(scratch_bytes, 4)?;
        flag.validate_projection_extent(4, 4)?;
        plan.check_scratch_alias(q8, flag, scratch_bytes)?;
        status.copy_from(&[0; 4])?;
        let (quantizer, projector) = self.grouped_down_kernels(plan.operation)?;
        self.quantize_grouped_down(plan, quantizer, QuantScratch { q8, flag }, status)?;
        let mut args = ffi::ProjectionArguments::new(plan.handles[0], q8, plan.handles[2], 2560, 640);
        let guard = self.enter()?;
        let launch = self.driver.api.launch_grouped_projection(projector.function, 640, plan.total as u32, &mut args);
        self.complete_launch(launch, args, guard)
    }
    fn grouped_down_kernels(&self, operation: FixedOperation) -> Result<(FixedKernel, FixedKernel)> {
        let guard = self.enter()?;
        let result = self
            .fixed_kernel(FixedOperation::CommonQuantize)
            .and_then(|q| self.fixed_kernel(operation).map(|p| (q, p)));
        combine(result, guard.finish())
    }
    fn quantize_grouped_down(
        &self,
        plan: &GroupedDownPlan,
        quantizer: FixedKernel,
        scratch: QuantScratch,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let QuantScratch { q8, flag } = scratch;
        let total = plan.total;
        // 640 is a multiple of32: flattening columns preserves every Q8
        // block, lane schedule, scale/sum and per-column original order.
        let mut args = ffi::Q8QuantizeArguments::new(plan.handles[1], q8, flag, (640 * total) as u32);
        let guard = self.enter()?;
        let launch =
            self.driver.api.launch_q8_quantize(quantizer.function, (640 * total).div_ceil(256) as u32, &mut args);
        self.complete_launch(launch, args, guard)?;
        let mut bytes = [0; 4];
        status.copy_to(&mut bytes)?;
        if u32::from_le_bytes(bytes) != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    pub fn copy_routed_down_column(
        &self,
        source: &DeviceBuffer<'_>,
        total: usize,
        index: usize,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.grouped_buffers(&[source, output])?;
        if !(1..=64).contains(&total) || source.bytes != total * 10240 || output.bytes != 10240 {
            return Err(Error::InvalidProjectionShape);
        }
        let src = source.handle.unwrap();
        let out = output.handle.unwrap();
        if out.overlaps(output.bytes, src, source.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let column = src.moe_group_down_column(total, index)?;
        self.copy_down_column_synced(out, column)
    }
    fn copy_down_column_synced(&self, out: ffi::BufferHandle, column: ffi::BufferHandle) -> Result<()> {
        let guard = self.enter()?;
        let copy = self.driver.api.copy_moe_down(out, column);
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }
}
/// Validated handles and extents of one grouped Down projection (weights, hidden, output).
struct GroupedDownPlan {
    operation: FixedOperation,
    handles: [ffi::BufferHandle; 3],
    bytes: [usize; 3],
    total: usize,
}
impl GroupedDownPlan {
    fn check_scratch_alias(&self, q8: ffi::BufferHandle, flag: ffi::BufferHandle, scratch_bytes: usize) -> Result<()> {
        for (h, n) in self.handles.into_iter().zip(self.bytes) {
            if q8.overlaps(scratch_bytes, h, n) || flag.overlaps(4, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if flag.overlaps(4, q8, scratch_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
}
