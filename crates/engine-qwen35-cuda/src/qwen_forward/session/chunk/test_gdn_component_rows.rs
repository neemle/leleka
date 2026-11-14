//! Test-only GDN chunk journal of 65 fabricated rows over a given prior, so the chunk capabilities (start, row, seal)
//! can be exercised without a real chunk transaction.

#[cfg(all(test, target_arch = "x86_64"))]
use super::TestGdnComponentRows;
#[cfg(test)]
use super::{
    BindingIdentity, Dimension, Error, GdnChunkAnchor, GdnChunkRow, GdnChunkSeal, GdnChunkStart, GdnPrior, Position,
    Rc, Result, TokenId, TokenLayer,
};

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl TestGdnComponentRows {
    pub(in crate::qwen_forward) fn new(prior: GdnPrior, binding: BindingIdentity) -> Result<Self> {
        let first = Position::new(prior.next_position(), crate::qwen_forward::contract::position_dimension())?;
        let end = first.get().checked_add(65).ok_or(Error::Overflow)?;
        let start = GdnChunkStart(Rc::new(GdnChunkAnchor {
            binding,
            chunk: Rc::new(()),
            layer: prior.layer(),
            prior,
            first,
            end,
            count: 65,
        }));
        start.validate_binding(&start.binding())?;
        Ok(Self { start, windows: [Rc::new(()), Rc::new(())] })
    }
    pub(in crate::qwen_forward) fn start(&self) -> GdnChunkStart {
        self.start.clone()
    }
    pub(in crate::qwen_forward) fn row(&self, index: usize) -> Result<GdnChunkRow> {
        if index >= 65 {
            return Err(Error::IdentityMismatch);
        }
        Ok(GdnChunkRow {
            start: self.start.clone(),
            index,
            identity: TokenLayer::new(
                TokenId::new(index as u64, Dimension::new(248320)?)?,
                Position::new(
                    self.start.0.first.get().checked_add(index as u64).ok_or(Error::Overflow)?,
                    crate::qwen_forward::contract::position_dimension(),
                )?,
                self.start.0.layer,
            ),
            proof: Rc::new(()),
            window: Some(self.windows[index / 64].clone()),
            key: Rc::new(()),
        })
    }
    pub(in crate::qwen_forward) fn seal(&self, cursor: usize) -> Result<GdnChunkSeal> {
        if cursor != 65 {
            return Err(Error::IdentityMismatch);
        }
        let seal = GdnChunkSeal { start: self.start.clone() };
        seal.validate(&self.start, cursor)?;
        Ok(seal)
    }
}
