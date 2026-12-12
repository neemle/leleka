//! Bank-side plan and journal access: profile read, doorbell sequence, empty plan publication, PCIe source retention,
//! GDN journal construction with operand checks, and the accessors of completed rows and windows.

use super::{
    Context, DeviceBuffer, DeviceRef, Error, MappedAllocation, OriginalGdnShape, OriginalGraphResources,
    OriginalVerifyBank,
    OriginalVerifyCanonicalGdn, OriginalVerifyGdnJournal, OriginalVerifyGdnWeights, OriginalVerifyRow,
    OriginalVerifyWindow, Rc, RefCell, Result, admit, combine, handle, kernels, poison, profile, resources, transport,
    zero,
};

impl<'ctx> OriginalVerifyBank<'ctx> {
    /// The window's GPU stage stamps, read only after the genuine post-window fences.
    pub(crate) fn read_profile(&self) -> Result<Vec<u64>> {
        let b = self.physical.prof.as_ref().ok_or(Error::InvalidQwenShape)?;
        self.validate_context(self.physical.context)?;
        let words = profile::profile_stamp_words(leleka_model_profile::MAX_LAYERS as usize);
        let mut bytes = zero(words * 8)?;
        let guard = self.physical.context.enter()?;
        let copy = self.physical.context.driver.api.copy_to(handle(b)?, &mut bytes);
        let sync = self.physical.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
            self.physical.failed.set(true);
            poison(self.physical.context);
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!());
        }
        combine(combine(copy, sync), pop)?;
        Ok(bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect())
    }
    pub fn doorbell_sequence(&self) -> Result<u32> {
        self.physical.mapped[9]
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .read_u32(0)
    }
    pub(crate) fn publish_empty_plan(&mut self, group: usize, ring: u32) -> Result<()> {
        if group > 1 || ring == 0 || ring > 96 {
            return Err(Error::InvalidQwenShape);
        }
        self.zero_plan_header(group)?;
        self.with_mapped_mut(11, |m| m.publish_u32(0, ring))?;
        self.with_mapped_mut(12, |m| m.raise_u32(0, ring))
    }
    /// The header words of the plan of `group` are zeroed in the mapped plan staging.
    fn zero_plan_header(&self, group: usize) -> Result<()> {
        let mut slot = self.physical.mapped[14].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let p = slot.as_mut().ok_or(Error::ContextPoisoned)?;
        let base = group * self.physical.layout.plan_i32 * 4;
        for o in [0, 4, 8, 16, (self.physical.layout.plan_i32 - self.geometry().max_t * self.geometry().k - 2) * 4] {
            p.write(base + o, &0i32.to_le_bytes())?
        }
        Ok(())
    }
    /// Runs `f` on the mapped staging `index`, which is borrowed exclusively for the call.
    fn with_mapped_mut(&self, index: usize, f: impl FnOnce(&mut MappedAllocation) -> Result<()>) -> Result<()> {
        let mut cell = self.physical.mapped[index].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        f(cell.as_mut().ok_or(Error::ContextPoisoned)?)
    }
    pub(crate) fn retain_pcie_source(&mut self, bank: Rc<crate::MappedExpertBank<'ctx>>) -> Result<()> {
        if !self.pcie_sources.iter().any(|b| Rc::ptr_eq(b, &bank)) {
            self.pcie_sources.try_reserve(1).map_err(|_| Error::HostAllocation)?;
            self.pcie_sources.push(bank)
        }
        Ok(())
    }
    /// Only after the copy stream drained (the window's own fence).
    pub(crate) fn release_pcie_sources(&mut self) {
        self.pcie_sources.clear()
    }
    pub fn close(self) -> Result<()> {
        let Self { physical, pcie_sources, .. } = self;
        let closed = match Rc::try_unwrap(physical) {
            Ok(mut owner) => owner.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        };
        drop(pcie_sources);
        closed
    }
    /// Fixed real layer operands and borrowed source weights remain alive inside
    /// the graph aggregate. No host-made readiness or arbitrary handles enter.
    pub fn gdn_journal(
        &self,
        canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
        weights: impl Into<Vec<OriginalVerifyGdnWeights<'ctx>>>,
        ple: Option<DeviceRef<'ctx>>,
    ) -> Result<OriginalVerifyGdnJournal<'ctx>> {
        let weights = weights.into();
        let (owned, arena) = self.journal_buffers(canonical)?;
        if weights.len() != canonical.inner.shape.layers {
            return Err(Error::InvalidQwenShape);
        }
        self.check_journal_weights(&weights, owned, arena)?;
        if let Some(history) = &ple {
            self.check_journal_ple(history, owned, arena)?;
        }
        Ok(OriginalVerifyGdnJournal {
            physical: self.physical.clone(),
            canonical: canonical.inner.clone(),
            weights,
            ple,
            commands: RefCell::new(Vec::new()),
        })
    }
    /// The canonical buffer and the arena of a journal; the two do not overlap.
    fn journal_buffers<'b>(
        &'b self,
        canonical: &'b OriginalVerifyCanonicalGdn<'ctx>,
    ) -> Result<(&'b DeviceBuffer<'ctx>, &'b DeviceBuffer<'ctx>)> {
        self.validate_context(self.physical.context)?;
        canonical.validate_context(self.physical.context)?;
        if canonical.inner.shape != OriginalGdnShape::of_geometry(&self.physical.layout.geometry) {
            return Err(Error::InvalidQwenShape);
        }
        let owned = canonical.inner.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let arena = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        if handle(owned)?.overlaps(owned.len(), handle(arena)?, arena.len()) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((owned, arena))
    }
    /// Every layer operand fits its size and overlaps neither the canonical buffer nor the arena.
    fn check_journal_weights(
        &self,
        weights: &[OriginalVerifyGdnWeights<'ctx>],
        owned: &DeviceBuffer<'ctx>,
        arena: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        let shape = OriginalGdnShape::of_geometry(&self.physical.layout.geometry);
        let [conv, alpha, beta, dt, a, norm] = shape.weight_bytes();
        for w in weights {
            for (b, n) in
                [(&w.conv, conv), (&w.alpha, alpha), (&w.beta, beta), (&w.dt, dt), (&w.a, a), (&w.norm, norm)]
            {
                admit(self.physical.context, b, n)?;
                if handle(b)?.overlaps(n, handle(owned)?, owned.len())
                    || handle(b)?.overlaps(n, handle(arena)?, arena.len())
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    fn check_journal_ple(
        &self,
        history: &DeviceBuffer<'ctx>,
        owned: &DeviceBuffer<'ctx>,
        arena: &DeviceBuffer<'ctx>,
    ) -> Result<()> {
        admit(self.physical.context, history, self.physical.layout.geometry.ple_history_words() * 4)?;
        if handle(history)?.overlaps(history.len(), handle(arena)?, arena.len())
            || handle(history)?.overlaps(history.len(), handle(owned)?, owned.len())
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
}
impl<'ctx> OriginalVerifyRow<'ctx> {
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate(c)?;
        if self.physical.generation.get() != self.generation {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(crate) fn residual(&self) -> Result<crate::ffi::BufferHandle> {
        self.validate_context(self.physical.context)?;
        let bytes = self.physical.layout.geometry.hc * self.physical.layout.geometry.n * 4;
        let s = self.physical.layout.span("R")?;
        let b = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        handle(b)?.checked_subspan(b.len(), s.offset + self.row * bytes, bytes)
    }
}
impl<'ctx> OriginalVerifyWindow<'ctx> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn first_position(&self) -> usize {
        self.position
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn sampled_ids(&self) -> Result<&[i32]> {
        self.validate_context(self.physical.context)?;
        Ok(&self.sampled_ids[..self.rows])
    }
    /// Exact outputs of this completed graph, not merely matching dimensions.
    pub fn validate_selection(&self, s: &crate::NativeHeadSelection) -> Result<()> {
        self.validate_context(self.physical.context)?;
        if s.position() != self.position as u64
            || s.vocabulary() != self.physical.layout.geometry.vocabulary
            || s.ids() != &self.sampled_ids[..self.rows]
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate(c)?;
        if self.physical.generation.get() != self.generation {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub(crate) fn residuals(&self) -> Result<crate::ffi::BufferHandle> {
        self.alias("R", self.rows * self.physical.layout.geometry.hc * self.physical.layout.geometry.n * 4)
    }
    pub(crate) fn tokens(&self) -> Result<crate::ffi::BufferHandle> {
        self.alias("tok", self.rows * 4)
    }
    pub(in super::super) fn alias(&self, name: &str, bytes: usize) -> Result<crate::ffi::BufferHandle> {
        self.validate_context(self.physical.context)?;
        let span = self.physical.layout.span(name)?;
        if bytes > span.bytes {
            return Err(Error::InvalidSize);
        }
        let b = self.physical.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        handle(b)?.checked_subspan(b.len(), span.offset, bytes)
    }
}
/// The journal resolves arena spans for the pure window plans.
impl kernels::ArenaMap for OriginalVerifyGdnJournal<'_> {
    fn span(&self, name: &str, offset: usize, bytes: usize) -> Result<u64> {
        self.physical.span(name, offset, bytes)
    }
}
impl resources::Sealed for OriginalVerifyGdnJournal<'_> {}
impl OriginalGraphResources for OriginalVerifyGdnJournal<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate(c)?;
        self.canonical.validate_context(c)
    }
}
