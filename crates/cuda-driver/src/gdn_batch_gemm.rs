//! Stage-local Option-B GEMM loan of the ONE model-lifetime native workspace.
//! No vendor owner, allocation, synchronization or row authority is minted here.
use crate::{DeviceBuffer, Error, GdnGemm, GdnStream, GemmShape, NativeBatchWorkspace, Result};

const DEQUANT_BYTES: usize = 10240 * 2560 * 2;

/// The exclusive workspace loan remains borrowed until the producer's complete
/// same-stream prefix drains. It cannot be stored in a model-persistent Box.
pub struct NativeGdnGemm<'loan, 'ctx> {
    workspace: &'loan mut NativeBatchWorkspace<'ctx>,
    stream: GdnStream,
}

impl<'loan, 'ctx> NativeGdnGemm<'loan, 'ctx> {
    pub(crate) fn new(workspace: &'loan mut NativeBatchWorkspace<'ctx>) -> Result<Self> {
        let stream = workspace.blas()?.stream();
        if stream == 0 {
            return Err(Error::InvalidDriverValue("native GDN shared stream"));
        }
        Ok(Self {
            workspace,
            stream: GdnStream::from_raw(stream),
        })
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
        if !(1..=64).contains(&shape.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let ordinary = matches!(
            (shape.rows, shape.depth),
            (10240, 2560) | (6144, 2560) | (2560, 6144) | (640, 2560) | (2560, 640)
        );
        if bf16 {
            let interleaved = (shape.rows, shape.depth, shape.ldy) == (48, 2560, 96)
                && matches!(shape.y_offset, 0 | 48);
            let moe = matches!((shape.rows, shape.depth), (512, 2560) | (1, 2560))
                && shape.ldy == shape.rows
                && shape.y_offset == 0;
            if (!interleaved && !moe) || (shape.beta != 0.0 && shape.beta != 1.0) {
                return Err(Error::InvalidQwenShape);
            }
        } else if !ordinary || shape.ldy != shape.rows || shape.y_offset != 0 || shape.beta != 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        let input_bytes = shape.tokens * shape.depth * 2;
        let matrix_bytes = shape.rows * shape.depth * 2;
        let output_bytes = shape.tokens * shape.ldy * 4;
        if x.bytes != input_bytes
            || y.bytes != output_bytes
            || (bf16 && w.bytes != matrix_bytes)
            || (!bf16
                && w.bytes != matrix_bytes
                && w.bytes != DEQUANT_BYTES
                && !(matches!((shape.rows, shape.depth), (640, 2560) | (2560, 640))
                    && w.bytes == 3_276_800))
        {
            return Err(Error::InvalidQwenShape);
        }
        // Validate WHOLE actual owners, including the unused dequantized tail.
        // Only the fixed matrix prefix is consumed by the original GEMM.
        for buffer in [x, w, y] {
            if !std::ptr::eq(buffer.context, context) {
                return Err(Error::ContextMismatch);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(buffer.bytes, 4)?;
            self.workspace.reject_alias(handle, buffer.bytes)?;
        }
        let xh = x.handle.ok_or(Error::ContextPoisoned)?;
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        let yh = y.handle.ok_or(Error::ContextPoisoned)?;
        if xh.overlaps(x.bytes, wh, w.bytes)
            || xh.overlaps(x.bytes, yh, y.bytes)
            || wh.overlaps(w.bytes, yh, y.bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        self.workspace.blas()?.gemm_gdn(
            bf16,
            xh,
            wh,
            yh,
            shape.tokens as i32,
            shape.rows as i32,
            shape.depth as i32,
            shape.ldy as i32,
            shape.y_offset,
            &shape.beta,
        )
    }
}

impl GdnGemm for NativeGdnGemm<'_, '_> {
    fn stream(&self) -> GdnStream {
        self.stream
    }
    fn f16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.enqueue(false, x, w, y, shape)
    }
    fn bf16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()> {
        self.enqueue(true, x, w, y, shape)
    }
}
