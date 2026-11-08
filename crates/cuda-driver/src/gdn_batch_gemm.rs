//! Stage-local Option-B GEMM loan of the ONE model-lifetime native workspace.
//! No vendor owner, allocation, synchronization or row authority is minted here.
use crate::ple_batch_ffi::{GdnGemmLayout, GemmDims, GemmOperands};
use crate::{DeviceBuffer, Error, GdnGemm, GdnStream, GemmShape, NativeBatchWorkspace, Result};

const DEQUANT_BYTES: usize = 10240 * 2560 * 2;

/// The exclusive workspace loan remains borrowed until the producer's complete
/// same-stream prefix drains. It cannot be stored in a model-persistent Box.
pub struct NativeGdnGemm<'loan, 'ctx> {
    workspace: &'loan mut NativeBatchWorkspace<'ctx>,
    stream: GdnStream,
}

/// The closed set of shapes: `tokens` in 1..=64; the BF16 gate/MoE matrices and the ordinary F16 projections.
fn admit_shape(bf16: bool, shape: &GemmShape) -> Result<()> {
    if !(1..=64).contains(&shape.tokens) {
        return Err(Error::InvalidQwenShape);
    }
    if bf16 { admit_bf16_shape(shape) } else { admit_f16_shape(shape) }
}

/// The BF16 gate/MoE matrices: the interleaved gate pair or the MoE router, with a beta of 0 or 1.
fn admit_bf16_shape(shape: &GemmShape) -> Result<()> {
    let interleaved = (shape.rows, shape.depth, shape.ldy) == (48, 2560, 96) && matches!(shape.y_offset, 0 | 48);
    let moe =
        matches!((shape.rows, shape.depth), (512, 2560) | (1, 2560)) && shape.ldy == shape.rows && shape.y_offset == 0;
    if (!interleaved && !moe) || (shape.beta != 0.0 && shape.beta != 1.0) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

/// The ordinary F16 projections: a closed set of matrices, a dense output and a beta of 0.
fn admit_f16_shape(shape: &GemmShape) -> Result<()> {
    let ordinary =
        matches!((shape.rows, shape.depth), (10240, 2560) | (6144, 2560) | (2560, 6144) | (640, 2560) | (2560, 640));
    if !ordinary || shape.ldy != shape.rows || shape.y_offset != 0 || shape.beta != 0.0 {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

/// The byte sizes of `x`, `w` and `y` agree with the shape.
fn admit_bytes(bf16: bool, shape: &GemmShape, [x, w, y]: [&DeviceBuffer<'_>; 3]) -> Result<()> {
    let input_bytes = shape.tokens * shape.depth * 2;
    let matrix_bytes = shape.rows * shape.depth * 2;
    let output_bytes = shape.tokens * shape.ldy * 4;
    if x.bytes != input_bytes
        || y.bytes != output_bytes
        || (bf16 && w.bytes != matrix_bytes)
        || (!bf16
            && w.bytes != matrix_bytes
            && w.bytes != DEQUANT_BYTES
            && !(matches!((shape.rows, shape.depth), (640, 2560) | (2560, 640)) && w.bytes == 3_276_800))
    {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

impl<'loan, 'ctx> NativeGdnGemm<'loan, 'ctx> {
    pub(crate) fn new(workspace: &'loan mut NativeBatchWorkspace<'ctx>) -> Result<Self> {
        let stream = workspace.blas()?.stream();
        if stream == 0 {
            return Err(Error::InvalidDriverValue("native GDN shared stream"));
        }
        Ok(Self { workspace, stream: GdnStream::from_raw(stream) })
    }

    fn enqueue(
        &self,
        bf16: bool,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        let context = self.workspace.context_for_gdn();
        self.workspace.validate_context(context)?;
        admit_shape(bf16, &shape)?;
        admit_bytes(bf16, &shape, [x, w, y])?;
        let [xh, wh, yh] = self.admit_owners(context, [x, w, y])?;
        let dims = GemmDims { tokens: shape.tokens as i32, outputs: shape.rows as i32, depth: shape.depth as i32 };
        let layout = GdnGemmLayout { is_bf16: bf16, ldy: shape.ldy as i32, y_offset: shape.y_offset };
        self.workspace.blas()?.gemm_gdn(GemmOperands { x: xh, w: wh, y: yh }, dims, layout, &shape.beta)
    }

    /// Validates WHOLE actual owners, including the unused dequantized tail; only the fixed matrix prefix is
    /// consumed by the original GEMM. Returns the `x`, `w`, `y` handles, none of which may overlap another.
    fn admit_owners(
        &self,
        context: &crate::Context<'_>,
        [x, w, y]: [&DeviceBuffer<'_>; 3],
    ) -> Result<[crate::ffi::BufferHandle; 3]> {
        let xh = self.admit_owner(context, x)?;
        let wh = self.admit_owner(context, w)?;
        let yh = self.admit_owner(context, y)?;
        if xh.overlaps(x.bytes, wh, w.bytes) || xh.overlaps(x.bytes, yh, y.bytes) || wh.overlaps(w.bytes, yh, y.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok([xh, wh, yh])
    }

    /// One owner of the context, with a live handle, a valid extent and no alias of the workspace.
    fn admit_owner(&self, context: &crate::Context<'_>, buffer: &DeviceBuffer<'_>) -> Result<crate::ffi::BufferHandle> {
        if !std::ptr::eq(buffer.context, context) {
            return Err(Error::ContextMismatch);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        self.workspace.reject_alias(handle, buffer.bytes)?;
        Ok(handle)
    }
}

impl GdnGemm for NativeGdnGemm<'_, '_> {
    fn stream(&self) -> GdnStream {
        self.stream
    }
    fn f16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.enqueue(false, x, w, y, shape)
    }
    fn bf16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.enqueue(true, x, w, y, shape)
    }
}
