//! Closed genuine grouped-column GU18/GU22 and experimental GU21/GU23 projections; scalar arithmetic unchanged.
use super::{
    Context, DeviceBuffer, Error, FixedOperation, NativeWeights, ProjectionKind, ProjectionSpec, Result, RoutedFormat,
    RoutedGateUpQ8, combine, ffi, projection_shape,
};
// used only by the GPU proofs of other cargo feature sets (`expert-tier-probe`)
#[allow(unused_imports)]
#[cfg(test)]
use super::{
    Bf16ProjectionShape, Cell, DenseFormat, Device, DownColumns, Driver, KV_RESIDENT_DEFAULT_CELLS,
    KV_RESIDENT_MIN_CELLS, MAX_CONTEXT_CELLS, OriginalGraphResources, OriginalHostKv, OriginalMtpCapture,
    OriginalMtpCoupledPlan, OriginalMtpKvFormat, OriginalMtpKvMode, OriginalMtpKvPlan, OriginalMtpKvStartup,
    OriginalMtpLoadPlan, OriginalMtpPlanError, OriginalMtpWeightBankPlan, OriginalSessionBytes, OriginalSessionControl,
    PhantomData, Q5KProjectionShape, Q6KProjectionShape, Rc, RefCell, ServingContext, TRAINED_CONTEXT_CELLS,
    bringup_trace_enabled, context,
};
// used only by the GPU proofs of other cargo feature sets (`expert-tier-probe`)
#[allow(unused_imports)]
#[cfg(all(test, all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
use super::{GdnGemm, GrBatchModule};
// used only by the GPU proofs of other cargo feature sets (`expert-tier-probe`)
#[allow(unused_imports)]
#[cfg(all(test, all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
use super::{OriginalNativeHeadGraphResources, OriginalVerifyGraphResources, OriginalVerifyWindowOps};
impl Context<'_> {
    pub fn project_routed_gate_up_columns(
        &self,
        weights: &DeviceBuffer<'_>,
        columns: &[&RoutedGateUpQ8<'_>],
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        self.project_routed_gate_up_columns_weight(NativeWeights::Raw(weights), columns, output, format)
    }
    pub(super) fn project_routed_gate_up_columns_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        columns: &[&RoutedGateUpQ8<'_>],
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let weights = weight_owner.buffer()?;
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let operation = gate_up_operation(format, columns.len())?;
        let weight_bytes = Self::admit_gate_up_shape(&weight_owner, columns.len(), output, format)?;
        let (weight, out) = self.admit_gate_up_handles(weights, output, weight_bytes, format)?;
        let pointers = self.gate_up_pointer_table(columns, out, output.bytes)?;
        let mut table = self.allocate(pointers.len())?;
        let launch = GateUpLaunch {
            operation,
            weight,
            out,
            weight_bytes: weights.bytes,
            out_bytes: output.bytes,
            columns: columns.len(),
        };
        let result = self.launch_gate_up_columns(&mut table, &pointers, &launch);
        combine(result, table.release())
    }
    fn admit_gate_up_shape(
        weight_owner: &NativeWeights<'_, '_>,
        columns: usize,
        output: &DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<usize> {
        if !(1..=64).contains(&columns) {
            return Err(Error::InvalidProjectionShape);
        }
        let shape =
            projection_shape(ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 640, columns: 2560 })?;
        weight_owner.validate(
            ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 640, columns: 2560 },
            shape.weight_bytes,
        )?;
        if output.bytes != columns * 2560 {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(shape.weight_bytes)
    }
    fn admit_gate_up_handles(
        &self,
        weights: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        weight_bytes: usize,
        format: RoutedFormat,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        if !std::ptr::eq(self, weights.context) || !std::ptr::eq(self, output.context) {
            return Err(Error::ContextMismatch);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let out = output.handle.ok_or(Error::ContextPoisoned)?;
        weight.validate_projection_extent(weight_bytes, ProjectionKind::Routed(format).weight_alignment())?;
        out.validate_projection_extent(output.bytes, 4)?;
        if out.overlaps(output.bytes, weight, weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((weight, out))
    }
    fn gate_up_pointer_table(
        &self,
        columns: &[&RoutedGateUpQ8<'_>],
        out: ffi::BufferHandle,
        out_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut pointers = Vec::new();
        pointers.try_reserve_exact(columns.len() * 8).map_err(|_| Error::BudgetExceeded)?;
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            for buffer in [column.activation, scratch] {
                self.check_gate_up_column_buffer(buffer, out, out_bytes)?;
            }
            if column.activation.bytes != 10240 || scratch.bytes != 2880 || self.common_quantizer.get().is_none() {
                return Err(Error::InvalidProjectionShape);
            }
            pointers.extend_from_slice(&scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address().to_le_bytes());
        }
        Ok(pointers)
    }
    fn check_gate_up_column_buffer(
        &self,
        buffer: &DeviceBuffer<'_>,
        out: ffi::BufferHandle,
        out_bytes: usize,
    ) -> Result<()> {
        if !std::ptr::eq(self, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        if out.overlaps(out_bytes, handle, buffer.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    fn launch_gate_up_columns(&self, table: &mut DeviceBuffer<'_>, pointers: &[u8], l: &GateUpLaunch) -> Result<()> {
        table.copy_from(pointers)?;
        let table_handle = table.handle.ok_or(Error::ContextPoisoned)?;
        table_handle.validate_projection_extent(pointers.len(), 8)?;
        if table_handle.overlaps(pointers.len(), l.out, l.out_bytes)
            || table_handle.overlaps(pointers.len(), l.weight, l.weight_bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        let kernel = {
            let guard = self.enter()?;
            let kernel = match self.fixed_kernel(l.operation) {
                Ok(value) => value,
                Err(error) => return combine(Err(error), guard.finish()),
            };
            combine(Ok(kernel), guard.finish())?
        };
        let mut arguments = ffi::ProjectionArguments::new(l.weight, table_handle, l.out, 640, 2560);
        let guard = self.enter()?;
        let launch = self.driver.api.launch_grouped_projection(kernel.function, 160, l.columns as u32, &mut arguments);
        self.complete_launch(launch, arguments, guard)
    }
    pub fn copy_routed_gate_up_column(
        &self,
        source: &DeviceBuffer<'_>,
        total: usize,
        index: usize,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let (source_handle, destination) = self.admit_gate_up_column(source, total, output)?;
        let column = source_handle.moe_group_column(total, index)?;
        let guard = self.enter()?;
        let copy = self.driver.api.copy_moe_group_column(destination, column);
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }
    fn admit_gate_up_column(
        &self,
        source: &DeviceBuffer<'_>,
        total: usize,
        output: &DeviceBuffer<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, source.context) || !std::ptr::eq(self, output.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=64).contains(&total) || source.bytes != total * 2560 || output.bytes != 2560 {
            return Err(Error::InvalidProjectionShape);
        }
        Self::gate_up_column_handles(source, output)
    }
    fn gate_up_column_handles(
        source: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let source_handle = source.handle.ok_or(Error::ContextPoisoned)?;
        let destination = output.handle.ok_or(Error::ContextPoisoned)?;
        destination.validate_projection_extent(2560, 4)?;
        if destination.overlaps(2560, source_handle, source.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((source_handle, destination))
    }
}
/// Validated handles and extents of one grouped Gate/Up projection launch.
struct GateUpLaunch {
    operation: FixedOperation,
    weight: ffi::BufferHandle,
    out: ffi::BufferHandle,
    weight_bytes: usize,
    out_bytes: usize,
    columns: usize,
}
fn gate_up_operation(format: RoutedFormat, columns: usize) -> Result<FixedOperation> {
    Ok(match format {
        RoutedFormat::IQ3_XXS => FixedOperation::GroupedIq3,
        RoutedFormat::IQ2_S => FixedOperation::GroupedIq2,
        RoutedFormat::IQ3_S if columns > 1 => FixedOperation::GroupedIq3SNc4,
        RoutedFormat::IQ3_S => FixedOperation::GroupedIq3S,
        RoutedFormat::IQ4_XS if columns > 1 => FixedOperation::GroupedIq4XsNc4,
        RoutedFormat::IQ4_XS => FixedOperation::GroupedIq4Xs,
        _ => return Err(Error::UnsupportedProjection),
    })
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod installed_tests {
    use super::*;
    fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> DeviceBuffer<'a> {
        let mut output = context.allocate(bytes.len()).unwrap();
        output.copy_from(bytes).unwrap();
        output
    }
    fn read(buffer: &DeviceBuffer<'_>, length: usize) -> Vec<u8> {
        let mut values = vec![0; length];
        buffer.copy_to(&mut values).unwrap();
        values
    }
    /// The 640 rows of one format's gate/up weights with a finite scale per block.
    fn weight_rows(block_bytes: usize) -> Vec<u8> {
        let stride = 10 * block_bytes;
        let mut raw = vec![0; 640 * stride];
        for (row, bytes) in raw.chunks_exact_mut(stride).enumerate() {
            for (block, bytes) in bytes.chunks_exact_mut(block_bytes).enumerate() {
                for (i, byte) in bytes.iter_mut().enumerate() {
                    *byte = ((row * 17 + block * 29 + i * 37 + 11) % 256) as u8;
                }
                bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
        }
        raw
    }
    /// The F32 activation of one column; every eleventh column is all signed zeros.
    fn input_bytes(column: usize) -> Vec<u8> {
        (0..2560)
            .flat_map(|i| {
                let value = if column % 11 == 0 {
                    if i % 2 == 0 { -0.0f32 } else { 0.0 }
                } else {
                    ((i % 31) as f32 - 15.0) / 8.0 + (column as f32) / 64.0
                };
                value.to_le_bytes()
            })
            .collect()
    }
    /// The context and the uploaded weights of one format.
    struct Group<'a> {
        context: &'a Context<'a>,
        weights: &'a DeviceBuffer<'a>,
        format: RoutedFormat,
        raw_len: usize,
    }
    /// A grouped refusal with no columns and a copy past the last column leave the output untouched.
    fn check_refusals(group: &Group<'_>, grouped: &mut DeviceBuffer<'_>, copied: &mut DeviceBuffer<'_>, total: usize) {
        let context = group.context;
        let saved = read(grouped, total * 2560);
        assert_eq!(
            context.project_routed_gate_up_columns(group.weights, &[], grouped, group.format),
            Err(Error::InvalidProjectionShape)
        );
        assert_eq!(read(grouped, total * 2560), saved);
        assert_eq!(
            context.copy_routed_gate_up_column(grouped, total, total, copied),
            Err(Error::InvalidProjectionShape)
        );
    }
    /// Every column of the grouped output equals the scalar projection of that column; the number of words.
    fn check_columns(group: &Group<'_>, refs: &[&RoutedGateUpQ8<'_>], grouped: &mut DeviceBuffer<'_>) -> usize {
        let (context, total, format) = (group.context, refs.len(), group.format);
        let actual = read(grouped, total * 2560);
        let mut scalar = context.allocate(2560).unwrap();
        let mut copied = context.allocate(2560).unwrap();
        let mut words = 0;
        for column in 0..total {
            context.project_routed_gate_up_prepared(group.weights, refs[column], &mut scalar, format).unwrap();
            let expected = read(&scalar, 2560);
            for word in expected.as_chunks::<4>().0 {
                assert!(f32::from_le_bytes(*word).is_finite());
            }
            assert_eq!(&actual[column * 2560..(column + 1) * 2560], expected, "{format:?} T{total} col{column}");
            context.copy_routed_gate_up_column(grouped, total, column, &mut copied).unwrap();
            assert_eq!(read(&copied, 2560), expected);
            words += 640;
        }
        check_refusals(group, grouped, &mut copied, total);
        scalar.release().unwrap();
        copied.release().unwrap();
        words
    }
    /// `total` columns prepared, projected as one group and compared; everything is released again.
    fn check_total(group: &Group<'_>, total: usize) -> usize {
        let context = group.context;
        let inputs: Vec<_> = (0..total).map(|column| upload(context, &input_bytes(column))).collect();
        let prepared: Vec<_> = inputs.iter().map(|input| context.prepare_routed_gate_up_q8(input).unwrap()).collect();
        let refs: Vec<_> = prepared.iter().collect();
        let mut grouped = upload(context, &vec![0xa5; total * 2560]);
        let allocated = context.allocated_bytes();
        context.project_routed_gate_up_columns(group.weights, &refs, &mut grouped, group.format).unwrap();
        assert_eq!(context.allocated_bytes(), allocated);
        let words = check_columns(group, &refs, &mut grouped);
        grouped.release().unwrap();
        for owner in prepared {
            owner.close().unwrap();
        }
        for input in inputs {
            input.release().unwrap();
        }
        assert_eq!(context.allocated_bytes(), group.raw_len);
        words
    }
    #[test]
    #[ignore = "root-only installed CUDA grouped projection gate"]
    fn installed_grouped_native_gu18_gu22_matches_actual_scalar_columns() {
        assert_eq!(crate::settings::var("LELEKA_STRA169_RUN_MOE_GROUP").unwrap(), "yes");
        let driver = Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(8 * 1024 * 1024).unwrap();
        let mut words = 0;
        for (format, block_bytes) in [(RoutedFormat::IQ3_XXS, 98), (RoutedFormat::IQ2_S, 82)] {
            let raw = weight_rows(block_bytes);
            let weights = upload(&context, &raw);
            let group = Group { context: &context, weights: &weights, format, raw_len: raw.len() };
            for total in [4, 16, 64] {
                words += check_total(&group, total);
            }
            assert_eq!(read(&weights, raw.len()), raw);
            weights.release().unwrap();
        }
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
        println!("MOE_GROUP PASS exact_words={words} formats=18,22 groups=4,16,64 no_model");
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "grouped_gu21_gu23_gpu.rs"]
mod grouped_gu21_gu23_gpu;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
#[path = "grouped_gu21_gu23_nc4_gpu.rs"]
mod grouped_gu21_gu23_nc4_gpu;
