//! Resource ownership of FullOwned, the scratch bank of the full forward: validation, role handles and addresses
//! inside the shared or private arena, ordered close of modules, mapped memory, scratch and extra banks, and Drop.

use super::{
    BufferHandle, CHUNKS, Context, DeviceBuffer, Error, FM, FullOwned, MtpOriginalInt8, OriginalMtpScalarPrefill, Rc,
    Result, aligned, checked, combine, physical_layout,
};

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
            self.validate_original(c, l)?;
        }
        if self.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    fn validate_original(&self, c: &Context<'_>, l: &physical_layout::Layout) -> Result<()> {
        checked(c, self.scratch.as_ref().ok_or(Error::ContextPoisoned)?, l.bytes)?;
        let extra = physical_layout::Layout::extra_sizes(&l.shape, self.weights.vocab, self.max_t, self.coupled)?;
        for (b, n) in self.extras.iter().zip(extra) {
            if n != 0 {
                checked(c, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
            }
        }
        Ok(())
    }
    pub(super) fn handle(&self, i: usize) -> Result<BufferHandle> {
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let n = *self.layout.sizes.get(i).ok_or(Error::InvalidSize)?;
        if let Some(l) = &self.original_layout {
            return self.original_handle(l, b, i, n);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, self.layout.offsets[i], n)
    }
    fn original_handle(
        &self,
        l: &physical_layout::Layout,
        b: &DeviceBuffer<'_>,
        i: usize,
        n: usize,
    ) -> Result<BufferHandle> {
        if let Some((role, offset)) = physical_layout::Layout::full_role(i) {
            return l.span(b, role, offset, n);
        }
        let slot = extra_slot(i)?;
        let b = self.extras[slot].as_ref().ok_or(Error::ContextPoisoned)?;
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, 0, n)
    }
    pub(super) fn address(&self, i: usize) -> Result<u64> {
        Ok(self.handle(i)?.qwen_address())
    }
    pub(super) fn combined(&self) -> Result<u64> {
        match &self.original_layout {
            Some(l) => {
                let scratch = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                Ok(l.span(scratch, 32, 0, self.shape.n * 4)?.qwen_address())
            }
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
                .is_some_and(|(a, b)| std::ptr::eq(Rc::as_ptr(a).cast::<()>(), Rc::as_ptr(b).cast::<()>()))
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
        let mut op = if self.context.is_poisoned() { Err(Error::ContextPoisoned) } else { self.context.synchronize() };
        if op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        op = self.close_modules(op);
        op = self.close_mapped(op);
        op = self.close_scratch(op);
        if self.original_layout.is_some() && op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        self.close_extras(op)
    }
    /// Poison the context and keep its driver alive when `result` is an error.
    fn retain_on_error(&self, result: &Result<()>) {
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
    }
    fn close_modules(&mut self, mut op: Result<()>) -> Result<()> {
        for m in self.modules.drain(..) {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        combine(Rc::try_unwrap(m).map_err(|_| Error::InvalidQwenShape).and_then(FM::close), g.finish())
                    }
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
        op
    }
    fn close_mapped(&mut self, op: Result<()>) -> Result<()> {
        let Some(mut m) = self.mapped.get_mut().take() else {
            return op;
        };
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
        self.retain_on_error(&r);
        combine(op, r)
    }
    fn close_scratch(&mut self, op: Result<()>) -> Result<()> {
        let Some(b) = self.scratch.take() else {
            return op;
        };
        combine(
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
        )
    }
    fn close_extras(&mut self, mut op: Result<()>) -> Result<()> {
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
/// The extras slot holding the Original layout's scratch role `i` (25..=30).
fn extra_slot(i: usize) -> Result<usize> {
    match i {
        25 => Ok(1),
        26 => Ok(2),
        27 => Ok(0),
        28 => Ok(3),
        29 => Ok(4),
        30 => Ok(5),
        _ => Err(Error::UnsupportedQwenOperation),
    }
}
impl Drop for FullOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
