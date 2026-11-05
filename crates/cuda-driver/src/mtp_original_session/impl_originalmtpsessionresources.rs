//! Moved out of the parent module by STRA-338: impl OriginalMtpSessionResources, fn session_native_asset, fn session_legacy_asset, impl SessionOwned.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpSessionResources<'ctx> {
    /// Crate-private intake called only from the real SessionState owner. Tables
    /// must be that owner's existing primary allocation, not newly generated data.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retain_primary(
        context: &'ctx Context<'ctx>,
        plan: OriginalMtpSessionPlan,
        primary: usize,
        form: OriginalMtpRopeForm,
        constants: [f32; 6],
        tables: Rc<DeviceBuffer<'ctx>>,
        table_offsets: [usize; 2],
        mrope: Option<Rc<DeviceBuffer<'ctx>>>,
    ) -> Result<Self> {
        if primary >= 12
            || constants.iter().any(|v| !v.is_finite())
            || constants[0] <= 0.0
            || constants[1] <= 0.0
            || constants[5] <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        // All pure plans are reconstructed to refuse forged inconsistent charges.
        let expected = OriginalMtpSessionPlan::from_primary(
            plan.max_cells,
            plan.experts_per_token,
            plan.max_t,
            plan.window as i64,
        )?;
        if plan.attention_capacity != expected.attention_capacity
            || plan.shared_rope_bytes != expected.shared_rope_bytes
            || plan.canonical_host_bytes != expected.canonical_host_bytes
            || plan.ring_cells != expected.ring_cells
            || plan.page_count != expected.page_count
            || plan.ring_slots != expected.ring_slots
            || plan.resident_slots != expected.resident_slots
        {
            return Err(Error::InvalidSize);
        }
        checked(context, &tables, tables.bytes)?;
        let whole = tables.handle.ok_or(Error::ContextPoisoned)?;
        let ch = whole.checked_subspan(tables.bytes, table_offsets[0], plan.shared_rope_bytes)?;
        let sh = whole.checked_subspan(tables.bytes, table_offsets[1], plan.shared_rope_bytes)?;
        if ch.overlaps(plan.shared_rope_bytes, sh, plan.shared_rope_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        if let Some(m) = &mrope {
            checked(
                context,
                m,
                plan.max_cells.checked_mul(12).ok_or(Error::InvalidSize)?,
            )?;
            let h = m.handle.ok_or(Error::ContextPoisoned)?;
            if h.overlaps(m.bytes, ch, plan.shared_rope_bytes)
                || h.overlaps(m.bytes, sh, plan.shared_rope_bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        let asset = if form == OriginalMtpRopeForm::LegacyTable {
            session_legacy_asset()
        } else {
            session_native_asset()
        }
        .ok_or(Error::UnsupportedQwenOperation)?;
        if asset.windows(8).any(|w| w == b"UNSEALED") {
            return Err(Error::UnsupportedQwenOperation);
        }
        let mut owned = SessionOwned {
            context,
            plan,
            primary,
            form,
            constants,
            tables,
            table_offsets,
            mrope,
            module: None,
            failed: Cell::new(false),
        };
        let g = context.enter().inspect_err(|_| {
            context.poison();
            context.retain_driver();
        })?;
        let loaded = FM::load(
            asset,
            if form == OriginalMtpRopeForm::LegacyTable {
                SESSION_LEGACY_ENTRIES
            } else {
                SESSION_NATIVE_ENTRIES
            },
        );
        let pop = g.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
            if let Ok(m) = loaded {
                std::mem::forget(m);
                return combine(Ok(()), pop).map(|()| unreachable!());
            }
            return combine(loaded.map(|_| ()), pop).map(|()| unreachable!());
        }
        owned.module = Some(loaded?);
        Ok(Self {
            inner: Rc::new(owned),
        })
    }
    pub fn plan(&self) -> OriginalMtpSessionPlan {
        self.inner.plan
    }
    pub fn primary_ordinal(&self) -> usize {
        self.inner.primary
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<SessionOwned<'ctx>>()
            + self.inner.module.as_ref().map_or(0, FM::metadata_bytes)
    }
    /// Actual table owners are shared with SessionState, not a new MTP allocation.
    pub fn additional_device_bytes(&self) -> usize {
        0
    }
    pub(crate) fn plan_rope(
        &self,
        data: Rc<DeviceBuffer<'ctx>>,
        offset: usize,
        heads: usize,
        positions: Rc<DeviceBuffer<'ctx>>,
        position_offset: usize,
    ) -> Result<OriginalMtpSessionRopePlan<'ctx>> {
        self.validate_context(self.inner.context)?;
        if !matches!(heads, 2 | 24) {
            return Err(Error::InvalidProjectionShape);
        }
        checked(self.inner.context, &data, data.bytes)?;
        checked(self.inner.context, &positions, positions.bytes)?;
        let dh = data.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            data.bytes,
            offset,
            heads * 256 * 4,
        )?;
        let ph = positions
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(positions.bytes, position_offset, heads * 4)?;
        if dh.qwen_address() % 16 != 0
            || ph.qwen_address() % 4 != 0
            || dh.overlaps(heads * 256 * 4, ph, heads * 4)
        {
            return Err(Error::OutputAliasesInput);
        }
        for source in std::iter::once(&self.inner.tables).chain(self.inner.mrope.iter()) {
            if dh.overlaps(
                heads * 256 * 4,
                source.handle.ok_or(Error::ContextPoisoned)?,
                source.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let [theta, fs, lo, hi, ext, ms] = self.inner.constants;
        let mt = self
            .inner
            .mrope
            .as_ref()
            .map(|b| {
                b.handle
                    .map(|h| h.qwen_address())
                    .ok_or(Error::ContextPoisoned)
            })
            .transpose()?
            .unwrap_or(0);
        let whole = self.inner.tables.handle.ok_or(Error::ContextPoisoned)?;
        let cos = whole
            .checked_subspan(
                self.inner.tables.bytes,
                self.inner.table_offsets[0],
                self.inner.plan.shared_rope_bytes,
            )?
            .qwen_address();
        let sin = whole
            .checked_subspan(
                self.inner.tables.bytes,
                self.inner.table_offsets[1],
                self.inner.plan.shared_rope_bytes,
            )?
            .qwen_address();
        let args = FA::new(vec![
            F::U64(dh.qwen_address()),
            F::U64(dh.qwen_address()),
            F::I32(heads as i32),
            F::I32(256),
            F::I32(64),
            F::F32(theta),
            F::F32(fs),
            F::F32(lo),
            F::F32(hi),
            F::F32(ext),
            F::F32(ms),
            F::U64(ph.qwen_address()),
            F::U64(mt),
            F::Words3([cos, sin, self.inner.plan.max_cells as u64]),
        ])?;
        Ok(OriginalMtpSessionRopePlan {
            session: Rc::clone(&self.inner),
            data,
            positions,
            args,
            heads,
        })
    }
}
pub(super) fn session_native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../mtp_original_session_native_rope.ptx"), "\0").as_bytes(), SESSION_NATIVE_ASSET_PIN)
}
pub(super) fn session_legacy_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../mtp_original_session_legacy_rope.ptx"), "\0").as_bytes(), SESSION_LEGACY_ASSET_PIN)
}
impl SessionOwned<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() || self.failed.get() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(c, &self.tables, self.tables.bytes)?;
        let whole = self.tables.handle.ok_or(Error::ContextPoisoned)?;
        for offset in self.table_offsets {
            whole.checked_subspan(self.tables.bytes, offset, self.plan.shared_rope_bytes)?;
        }
        if let Some(m) = &self.mrope {
            checked(c, m, self.plan.max_cells * 12)?;
        }
        Ok(())
    }
}
