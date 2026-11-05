//! Moved out of the parent module by STRA-338: impl FullOwned, impl Drop_for_FullOwned.

#[allow(unused_imports)]
use super::*;

impl FullOwned<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() || self.failed.get() || self.scratch.is_none() {
            return Err(Error::ContextPoisoned);
        }
        self.weights.validate_context(c)?;
        if let Some(l) = &self.original_layout {
            checked(
                c,
                self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                l.bytes,
            )?;
            for (b, n) in self.extras.iter().zip(physical_layout::Layout::extra_sizes(
                self.weights.vocab,
                self.max_t,
                self.coupled,
            )?) {
                if n != 0 {
                    checked(c, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
                }
            }
        }
        if self
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub(super) fn handle(&self, i: usize) -> Result<BufferHandle> {
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let n = *self.layout.sizes.get(i).ok_or(Error::InvalidSize)?;
        if let Some(l) = &self.original_layout {
            if let Some((role, offset)) = physical_layout::Layout::full_role(i) {
                return l.span(b, role, offset, n);
            }
            let slot = match i {
                25 => 1,
                26 => 2,
                27 => 0,
                28 => 3,
                29 => 4,
                30 => 5,
                _ => return Err(Error::UnsupportedQwenOperation),
            };
            let b = self.extras[slot].as_ref().ok_or(Error::ContextPoisoned)?;
            return b
                .handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(b.bytes, 0, n);
        }
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, self.layout.offsets[i], n)
    }
    pub(super) fn address(&self, i: usize) -> Result<u64> {
        Ok(self.handle(i)?.qwen_address())
    }
    pub(super) fn combined(&self) -> Result<u64> {
        match &self.original_layout {
            Some(l) => Ok(l
                .span(
                    self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                    32,
                    0,
                    10240,
                )?
                .qwen_address()),
            None => self.address(24),
        }
    }
    pub(super) fn attention(&self, ring: &MtpOriginalInt8<'_>) -> Result<(u64, u64, u64, u64)> {
        match &self.original_layout {
            Some(l) => {
                let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                let pa = l.span(b, 26, 0, l.sizes[26])?.qwen_address();
                Ok((
                    pa,
                    pa + (CHUNKS * 24 * 256 * 4) as u64,
                    pa + (CHUNKS * 24 * 257 * 4) as u64,
                    l.span(b, 4, 0, l.sizes[4])?.qwen_address(),
                ))
            }
            None => Ok((
                ring.address(12)?,
                ring.sub(12, CHUNKS * 24 * 256 * 4, CHUNKS * 24 * 4)?,
                ring.sub(12, CHUNKS * 24 * 257 * 4, CHUNKS * 24 * 4)?,
                ring.address(13)?,
            )),
        }
    }
    pub(super) fn shares_original(&self, scalar: &OriginalMtpScalarPrefill<'_>) -> bool {
        self.original_layout.is_some()
            && scalar.original_layout.is_some()
            && self.max_t == scalar.max_t
            && self
                .scratch
                .as_ref()
                .zip(scalar.scratch.as_ref())
                .is_some_and(|(a, b)| {
                    std::ptr::eq(Rc::as_ptr(a).cast::<()>(), Rc::as_ptr(b).cast::<()>())
                })
    }
    pub(super) fn logits(&self) -> Result<u64> {
        if self.original_layout.is_some() {
            let b = self.extras[6].as_ref().ok_or(Error::ContextPoisoned)?;
            return Ok(b
                .handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(b.bytes, 0, self.weights.vocab * 4)?
                .qwen_address());
        }
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let offset = self.layout.bytes - aligned(self.weights.vocab * 4)?;
        Ok(b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, offset, self.weights.vocab * 4)?
            .qwen_address())
    }
    pub(super) fn mapped_address(&self, o: usize, n: usize) -> Result<u64> {
        self.mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(o, n)
    }
    pub(super) fn close(&mut self) -> Result<()> {
        self.failed.set(true);
        let mut op = if self.context.is_poisoned() {
            Err(Error::ContextPoisoned)
        } else {
            self.context.synchronize()
        };
        if op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        for m in self.modules.drain(..) {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(
                        Rc::try_unwrap(m)
                            .map_err(|_| Error::InvalidQwenShape)
                            .and_then(FM::close),
                        g.finish(),
                    ),
                    Err(e) => {
                        self.context.poison();
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            op = combine(op, r);
        }
        if let Some(mut m) = self.mapped.get_mut().take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        self.context.poison();
                        self.context.retain_driver();
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            op = combine(op, r);
        }
        if let Some(b) = self.scratch.take() {
            op = combine(
                op,
                if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    match Rc::try_unwrap(b) {
                        Ok(b) => b.release(),
                        Err(b) => {
                            if self.original_layout.is_some() {
                                drop(b);
                                Ok(())
                            } else {
                                Err(Error::InvalidQwenShape)
                            }
                        }
                    }
                },
            );
        }
        if self.original_layout.is_some() && op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        for b in &mut self.extras {
            if let Some(b) = b.take() {
                let result = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if result.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                op = combine(op, result);
            }
        }
        op
    }
}
impl Drop for FullOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
