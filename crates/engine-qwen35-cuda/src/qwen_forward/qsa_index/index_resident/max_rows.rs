//! Legacy device mirror of the pooled index keys (`QsaIndexKeyCache`, one entry per attention layer) and the plan
//! that brings it from one `QsaPrior` to its successor: reload, append one pooled row, or change only the spare row.
//! Reset, replay and speculative branches are misses. A layer's mirror is allocated on its first selection.

#[cfg(all(test, target_arch = "x86_64"))]
use super::combined_qsa_observer;
use super::{
    BindingIdentity, BlockQuery, Cell, Context, Entry, Error, QsaIndexKeyCache, QsaPrior, QsaSelectionRequest,
    ROW_BYTES, Rc, Result, Update, admit_budget, device_peak, driver_error, reserve, select_with_keys, validate_values,
};

/// Pooled key rows of a serving context of `bound_cells` (`65537` at 262144 cells).
pub(super) fn max_rows(bound_cells: u64) -> usize {
    bound_cells as usize / 4 + 1
}
pub(super) fn update(old: &QsaPrior, next: &QsaPrior) -> Result<Update> {
    old.validate_extent()?;
    next.validate_extent()?;
    if old.same_state(next) {
        return Ok(Update::Reuse);
    }
    // Reset/replay, speculative branches and unrelated sessions are misses.
    // Weak parent does not retain an unbounded chain of prior state versions.
    if !next.0.parent.upgrade().is_some_and(|parent| Rc::ptr_eq(&parent, &old.0)) {
        return Ok(Update::Reload);
    }
    if !old.0.binding.matches(&next.0.binding)
        || !old.0.owner.matches(&next.0.owner)
        || old.layer() != next.layer()
        || old.next_position().checked_add(1) != Some(next.next_position())
    {
        return Err(Error::IdentityMismatch);
    }
    append_rows(old, next)
}
/// The consecutive successor appends its new pooled row, or only a changed spare row.
fn append_rows(old: &QsaPrior, next: &QsaPrior) -> Result<Update> {
    if old.0.pooled.len() == next.0.pooled.len() {
        // QsaPending has proved spare row invariant for positions after zero.
        if old.0.dead.iter().zip(&next.0.dead).all(|(a, b)| a.to_bits() == b.to_bits()) {
            Ok(Update::Reuse)
        } else {
            Ok(Update::Append(old.0.pooled.len()))
        }
    } else if old.0.pooled.len().checked_add(1) == Some(next.0.pooled.len()) {
        Ok(Update::Append(old.0.pooled.len()))
    } else {
        Err(Error::InvalidDimension)
    }
}
pub(super) fn capacity(rows: usize, bound_cells: u64) -> Result<usize> {
    if rows == 0 || rows > max_rows(bound_cells) {
        return Err(Error::InvalidDimension);
    }
    Ok(max_rows(bound_cells))
}
pub(super) fn upload_words(values: &[f32]) -> Result<Vec<u8>> {
    validate_values(values, values.len())?;
    let mut bytes = reserve(values.len().checked_mul(4).ok_or(Error::Overflow)?)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
pub(super) fn delta(next: &QsaPrior, offset: usize) -> Result<Vec<u8>> {
    if offset > next.0.pooled.len() || next.0.pooled.len() - offset > 1 {
        return Err(Error::InvalidDimension);
    }
    let mut values = reserve(256)?;
    if let Some(row) = next.0.pooled.get(offset) {
        values.extend_from_slice(row.as_ref());
    }
    values.extend_from_slice(&next.0.dead);
    upload_words(&values)
}
impl<'ctx> QsaIndexKeyCache<'ctx> {
    /// Bytes of one layer's mirror (`max_rows` pooled key rows) of a serving context of `bound_cells`.
    pub(super) fn layer_bytes(bound_cells: u64) -> Result<usize> {
        max_rows(bound_cells).checked_mul(ROW_BYTES).ok_or(Error::Overflow)
    }
    /// The mirror serves the legacy host-canonical QSA path (`qsa_index.rs`, `QsaPrior`); the serve path keeps its
    /// keys in the resident index (`OriginalQsaResidentIndex`) and never calls `select`, so the per-layer 32 MiB
    /// buffers (384 MiB, 408 MiB for the driver) are allocated by the first `select` of a layer, not at construction.
    /// `LELEKA_FOOTPRINT_LEGACY=1` allocates all of them here, as before.
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
        settings: &crate::settings::Settings,
    ) -> Result<Self> {
        Self::with_eager(
            binding,
            context,
            failed,
            crate::qwen_forward::original_serve_config::legacy_footprint(settings),
        )
    }
    pub(super) fn with_eager(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
        eager: bool,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        Self::admit_mirror(&binding, context, eager)?;
        let mut cache = Self {
            binding,
            context,
            failed,
            entries: std::iter::repeat_with(|| None).take(context.dims().qsa_layers()).collect(),
            #[cfg(test)]
            uploads: 0,
        };
        if eager {
            for slot in 0..cache.entries.len() {
                if let Err(primary) = cache.ensure(slot) {
                    let _ = cache.close();
                    return Err(primary);
                }
            }
        }
        Ok(cache)
    }
    /// Lazy: only the transient peak of one selection must fit; eager: the whole mirror too.
    fn admit_mirror(binding: &BindingIdentity, context: &Context<'_>, eager: bool) -> Result<()> {
        let bytes = Self::layer_bytes(binding.bound_cells())?;
        let total = bytes.checked_mul(context.dims().qsa_layers()).ok_or(Error::Overflow)?;
        let charge = if eager { total } else { 0 };
        if context
            .allocated_bytes()
            .checked_add(charge)
            .and_then(|n| n.checked_add(device_peak(binding.bound_cells() as usize)))
            .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    /// The layer's mirror, allocated when it is first needed.
    pub(super) fn ensure(&mut self, slot: usize) -> Result<&mut Entry<'ctx>> {
        if self.entries[slot].is_none() {
            let buffer = self.context.allocate(Self::layer_bytes(self.binding.bound_cells())?).map_err(driver_error)?;
            self.entries[slot] = Some(Entry { prior: None, buffer });
        }
        self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)
    }
    /// Layers whose mirror exists (0 on the serve path).
    #[cfg(test)]
    pub(super) fn allocated_layers(&self) -> usize {
        self.entries.iter().flatten().count()
    }
    pub(in crate::qwen_forward) fn select(
        &mut self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        request: QsaSelectionRequest<'_>,
    ) -> Result<Box<[i32]>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.check_select(binding, context, request)?;
        let next = request.candidate;
        let slot = next.layer().get() as usize / 4;
        let rows = next.0.pooled.len().checked_add(1).ok_or(Error::Overflow)?;
        let action = self.plan(slot, rows, next)?;
        let result = self.apply_action(slot, action, request);
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    fn check_select(
        &self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        request: QsaSelectionRequest<'_>,
    ) -> Result<()> {
        let QsaSelectionRequest { candidate: next, index_query: iq, position: p } = request;
        if !self.binding.matches(binding)
            || !next.0.binding.matches(binding)
            || !std::ptr::eq(self.context, context)
            || next.next_position() != u64::from(p) + 1
        {
            return Err(Error::IdentityMismatch);
        }
        if next.layer().get() >= 48 || next.layer().get() % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        next.validate_extent()?;
        validate_values(iq, 512)?;
        validate_values(&next.0.dead, 128)?;
        admit_budget(context)
    }
    /// The layer's mirror is sized for `rows`; how it is brought up to `next`.
    fn plan(&mut self, slot: usize, rows: usize, next: &QsaPrior) -> Result<Update> {
        let bound_cells = self.binding.bound_cells();
        let entry = self.ensure(slot)?;
        if entry.buffer.len() != capacity(rows, bound_cells)?.checked_mul(ROW_BYTES).ok_or(Error::Overflow)? {
            return Err(Error::InvalidDimension);
        }
        Ok(entry.prior.as_ref().map(|old| update(old, next)).transpose()?.unwrap_or(Update::Reload))
    }
    fn apply_action(&mut self, slot: usize, action: Update, request: QsaSelectionRequest<'_>) -> Result<Box<[i32]>> {
        let QsaSelectionRequest { candidate: next, index_query: iq, position: p } = request;
        match action {
            Update::Reload => self.reload(slot, next)?,
            Update::Append(row) => self.append_row(slot, next, row)?,
            Update::Reuse => {
                self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)?.prior = Some(next.clone());
            }
        }
        let entry = self.entries[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        let query = BlockQuery { dead: &next.0.dead, index_query: iq, position: p, is_retained: true };
        let ids = select_with_keys(self.context, &entry.buffer, query)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::action(match action {
            Update::Reload => 0,
            Update::Append(_) => 1,
            Update::Reuse => 2,
        });
        Ok(ids)
    }
    fn reload(&mut self, slot: usize, next: &QsaPrior) -> Result<()> {
        let values = next.score_keys()?;
        let bytes = upload_words(&values)?;
        let entry = self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)?;
        entry.buffer.copy_from_range(0, &bytes).map_err(driver_error)?;
        entry.prior = Some(next.clone());
        #[cfg(test)]
        {
            self.uploads += (next.0.pooled.len() + 1) * ROW_BYTES;
        }
        Ok(())
    }
    fn append_row(&mut self, slot: usize, next: &QsaPrior, row: usize) -> Result<()> {
        let bytes = delta(next, row)?;
        let entry = self.entries[slot].as_mut().ok_or(Error::IdentityMismatch)?;
        entry
            .buffer
            .copy_from_range(row.checked_mul(ROW_BYTES).ok_or(Error::Overflow)?, &bytes)
            .map_err(driver_error)?;
        entry.prior = Some(next.clone());
        #[cfg(test)]
        {
            self.uploads += bytes.len();
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        let mut error = self.failed.get().then_some(Error::CudaExecution);
        for entry in self.entries.into_iter().flatten() {
            if let Err(e) = entry.buffer.release().map_err(driver_error) {
                self.failed.set(true);
                error.get_or_insert(e);
            }
        }
        error.map_or(Ok(()), Err)
    }
}
