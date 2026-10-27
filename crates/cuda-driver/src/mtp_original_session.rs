//! Actual primary QSA geometry/RoPE borrow for Original MTP. No session or
//! numerical completion is inferred from geometry; Root authenticates its actor.
use super::*;
#[derive(Clone, Copy, Debug)]
pub struct OriginalMtpSessionPlan {
    max_cells: usize,
    experts_per_token: usize,
    max_t: usize,
    window: usize,
    ring_cells: usize,
    attention_capacity: usize,
    page_count: usize,
    ring_slots: usize,
    resident_slots: usize,
    shared_rope_bytes: usize,
    canonical_host_bytes: usize,
}
impl OriginalMtpSessionPlan {
    /// Pure literal mtp.cpp208–247 geometry; no allocation/canonical certificate.
    pub fn from_primary(max_cells: usize, k: usize, max_t: usize, window: i64) -> Result<Self> {
        if max_cells == 0 || max_cells > i32::MAX as usize || k != 10 || !(1..=8).contains(&max_t) {
            return Err(Error::InvalidQwenShape);
        }
        let w = if window > 0 && (window as u64) < max_cells as u64 {
            window as usize
        } else {
            0
        };
        let ring_cells = if w == 0 {
            0
        } else {
            w.checked_add(4 * max_t + 64).ok_or(Error::InvalidSize)?
        };
        let cap = if w > 0 { w } else { max_cells }
            .checked_add(63)
            .ok_or(Error::InvalidSize)?
            / 64
            * 64;
        let pages = max_cells.div_ceil(4);
        let rope = max_cells.checked_mul(32 * 4).ok_or(Error::InvalidSize)?;
        let host = pages
            .checked_mul(4224)
            .and_then(|n| n.checked_add(4 * 256))
            .ok_or(Error::InvalidSize)?;
        Ok(Self {
            max_cells,
            experts_per_token: k,
            max_t,
            window: w,
            ring_cells,
            attention_capacity: cap,
            page_count: pages,
            ring_slots: if ring_cells > 0 {
                ring_cells.div_ceil(4)
            } else {
                pages
            },
            resident_slots: pages,
            shared_rope_bytes: rope,
            canonical_host_bytes: host,
        })
    }
    pub fn max_cells(&self) -> usize {
        self.max_cells
    }
    pub fn experts_per_token(&self) -> usize {
        self.experts_per_token
    }
    pub fn max_t(&self) -> usize {
        self.max_t
    }
    pub fn window(&self) -> usize {
        self.window
    }
    pub fn ring_cells(&self) -> usize {
        self.ring_cells
    }
    pub fn attention_capacity(&self) -> usize {
        self.attention_capacity
    }
    pub fn page_count(&self) -> usize {
        self.page_count
    }
    pub fn ring_slots(&self) -> usize {
        self.ring_slots
    }
    pub fn resident_slots(&self) -> usize {
        self.resident_slots
    }
    pub fn shared_rope_bytes(&self) -> usize {
        self.shared_rope_bytes
    }
    pub fn canonical_host_bytes(&self) -> usize {
        self.canonical_host_bytes
    }
    /// Existing frozen bank is this literal geometry only. Do not silently price
    /// one max_cells and then run another arena or attention-capacity geometry.
    pub fn validate_existing_int8_bank(&self) -> Result<()> {
        if self.max_cells != MTP_ORIGINAL_MAX_CELLS || self.window != MTP_ORIGINAL_WINDOW {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }
    pub fn validate_window(&self, first: usize, rows: usize) -> Result<()> {
        if rows == 0
            || rows > self.max_t
            || first.checked_add(rows).is_none_or(|n| n > self.max_cells)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpRopeForm {
    NativeAnalytic,
    NativeTable,
    LegacyTable,
}
struct SessionOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    plan: OriginalMtpSessionPlan,
    primary: usize,
    form: OriginalMtpRopeForm,
    constants: [f32; 6],
    tables: Rc<DeviceBuffer<'ctx>>,
    table_offsets: [usize; 2],
    mrope: Option<Rc<DeviceBuffer<'ctx>>>,
    module: Option<FM>,
    failed: Cell<bool>,
}
/// Actual primary table and optional positional owners; geometry is a config,
/// never a replacement for Root's real SessionState/binding/epoch authority.
#[derive(Clone)]
pub struct OriginalMtpSessionResources<'ctx> {
    inner: Rc<SessionOwned<'ctx>>,
}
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
const SESSION_NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((10519, [133, 183, 239, 124, 165, 148, 61, 189, 113, 7, 16, 107, 48, 41, 213, 2, 123, 70, 68, 20, 141, 112, 5, 164, 125, 239, 127, 169, 1, 163, 215, 10]));
fn session_native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("mtp_original_session_native_rope.ptx"), "\0").as_bytes(), SESSION_NATIVE_ASSET_PIN)
}
const SESSION_LEGACY_ASSET_PIN: Option<(usize, [u8; 32])> = Some((12203, [155, 186, 59, 53, 133, 12, 227, 134, 158, 50, 197, 108, 157, 230, 106, 6, 82, 105, 17, 136, 244, 199, 255, 29, 196, 177, 238, 155, 47, 157, 13, 159]));
fn session_legacy_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("mtp_original_session_legacy_rope.ptx"), "\0").as_bytes(), SESSION_LEGACY_ASSET_PIN)
}
const SESSION_NATIVE_ENTRIES: &[&std::ffi::CStr] = &[c"mtp_session_analytic", c"mtp_session_table"];
const SESSION_LEGACY_ENTRIES: &[&std::ffi::CStr] = &[c"mtp_session_legacy"];
impl SessionOwned<'_> {
    fn validate(&self, c: &Context<'_>) -> Result<()> {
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
impl Drop for SessionOwned<'_> {
    fn drop(&mut self) {
        if let Some(m) = self.module.take() {
            let op = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if op.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
        }
        if self.context.is_poisoned() {
            std::mem::forget(Rc::clone(&self.tables));
            if let Some(m) = &self.mrope {
                std::mem::forget(Rc::clone(m));
            }
        }
    }
}
/// Only an actual retained owning plan may enqueue; returns no completion bit.
pub(crate) struct OriginalMtpSessionRopePlan<'ctx> {
    session: Rc<SessionOwned<'ctx>>,
    data: Rc<DeviceBuffer<'ctx>>,
    positions: Rc<DeviceBuffer<'ctx>>,
    args: FA,
    heads: usize,
}
impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpSessionRopePlan<'_> {}
impl OriginalGraphResources for OriginalMtpSessionRopePlan<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.session.validate(c)?;
        checked(c, &self.data, self.data.bytes)?;
        checked(c, &self.positions, self.positions.bytes)?;
        Ok(())
    }
}
impl OriginalMtpSessionRopePlan<'_> {
    pub(crate) fn capture(&mut self, c: &mut OriginalCapture<'_, '_>) -> Result<()> {
        self.validate_context(self.session.context)?;
        let stream = c.stream_handle(self.session.context)?;
        let index = match self.session.form {
            OriginalMtpRopeForm::NativeAnalytic => 0,
            OriginalMtpRopeForm::NativeTable => 1,
            OriginalMtpRopeForm::LegacyTable => 2,
        };
        let grid = if index == 2 {
            [self.heads.div_ceil(128) as u32, 1, 1]
        } else {
            [1, self.heads as u32, 1]
        };
        let entry = if index == 2 { 0 } else { index };
        let op = self
            .session
            .module
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .launch(entry, grid, [128, 1, 1], 0, stream, &mut self.args);
        if op.is_err() {
            self.session.failed.set(true);
            self.session.context.poison();
            self.session.context.retain_driver();
        }
        op
    }
}

/// Sealed-state of the two compiled MTP session assets (probe only).
pub(crate) fn session_assets_sealed() -> [(&'static str, bool); 2] {
    [
        ("mtp_session.native", session_native_asset().is_some()),
        ("mtp_session.legacy", session_legacy_asset().is_some()),
    ]
}
