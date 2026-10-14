//! IntegerIQ3 policy only: preserve the original Down20/42 emitted arithmetic.
//! Reuse actual native Q8_1 already produced from this owned hidden lease.
use super::*;

impl MmqWorkspace<'_> {
    pub(super) fn project_native_down(&self, weights: &MmqWeights<'_>, tokens: u32) -> Result<()> {
        self.check()?;
        if self.native_integer.is_none() || !(1..=64).contains(&tokens) {
            return Err(Error::UnsupportedProjection);
        }
        let (format, operation) = match weights.format {
            MmqFormat::Iq4NlDown => (RoutedFormat::IQ4_NL, FixedOperation::GroupedDownIq4),
            MmqFormat::Q2Down => (RoutedFormat::Q2_0, FixedOperation::GroupedDownQ2),
            _ => return Err(Error::UnsupportedProjection),
        };
        let spec = ProjectionSpec {
            kind: ProjectionKind::Routed(format),
            rows: 2560,
            columns: 640,
        };
        let shape = projection_shape(spec)?;
        let owner = NativeWeights::Dual(weights);
        owner.validate(spec, shape.weight_bytes)?;
        let weight = owner.buffer()?;
        let native = self
            .native_activation
            .as_ref()
            .ok_or(Error::UnsupportedProjection)?
            .buffer()?;
        if !std::ptr::eq(self.context, weights.context)
            || !std::ptr::eq(self.context, weight.context)
            || !std::ptr::eq(self.context, native.context)
        {
            return Err(Error::ContextMismatch);
        }
        let wh = weight.handle.ok_or(Error::ContextPoisoned)?;
        let qh = native.handle.ok_or(Error::ContextPoisoned)?;
        let oh = self.handle(DOWN, tokens as usize * 10240, 4)?;
        let q8_bytes = tokens as usize * 720;
        if q8_bytes > native.bytes {
            return Err(Error::InvalidProjectionShape);
        }
        qh.validate_projection_extent(native.bytes, 4)?;
        let spans = [
            (wh, weight.bytes),
            (qh, native.bytes),
            (oh, self.buffer(DOWN)?.bytes),
        ];
        for i in 0..spans.len() {
            for j in i + 1..spans.len() {
                if spans[i].0.overlaps(spans[i].1, spans[j].0, spans[j].1) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        // quantize_native(HIDDEN, DOWN_Q8, layout) completed directly before
        // this call, including the original quantizer status and finite proof.
        // Its native Q8 owner remains live; no gather/quantizer can overwrite it
        // while this exclusive MmqHidden lease is consumed by Down.
        let guard = self.context.enter()?;
        let kernel = combine(self.context.fixed_kernel(operation), guard.finish())?;
        let mut queued = commands()?;
        queued.push(QueuedCommand::NativeDown(
            kernel.function,
            tokens,
            ffi::ProjectionArguments::new(wh, qh, oh, 2560, 640),
        ));
        // Keep original grouped kernel geometry (640,T)/(32,4) and same stream.
        // The queued ABI Box survives launch/sync/pop. Only the existing actual
        // finite output witness can mint FiniteMmqOutput; cleanup is unchanged.
        self.finish_finite(queued, DOWN, tokens as usize * 2560, false)
    }
}
