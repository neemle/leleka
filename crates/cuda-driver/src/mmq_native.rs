//! Producer-certified logical native weight span without a fabricated buffer view.
use super::*;
pub(crate) enum NativeWeights<'borrow, 'ctx> {
    Raw(&'borrow DeviceBuffer<'ctx>),
    Dual(&'borrow mmq::MmqWeights<'ctx>),
}
impl<'ctx> NativeWeights<'_, 'ctx> {
    pub(crate) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        match self {
            Self::Raw(b) => Ok(b),
            Self::Dual(w) => w.native_buffer(),
        }
    }
    pub(crate) fn validate(&self, spec: ProjectionSpec, logical: usize) -> Result<()> {
        let b = self.buffer()?;
        match self {
            Self::Raw(_) if b.bytes == logical => Ok(()),
            Self::Dual(w) => {
                let expected = w.native_spec();
                let l = w.native_layout()?;
                if spec.kind != expected.kind
                    || spec.rows != expected.rows
                    || spec.columns != expected.columns
                    || logical != l.raw_weight
                    || b.bytes != l.weight
                {
                    return Err(Error::InvalidProjectionShape);
                }
                b.handle
                    .ok_or(Error::ContextPoisoned)?
                    .validate_projection_extent(b.bytes, spec.kind.weight_alignment())
            }
            _ => Err(Error::InvalidProjectionShape),
        }
    }
}
