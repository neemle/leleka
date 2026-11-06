//! Moved out of the parent module by STRA-338: impl OriginalSessionLayout, impl OriginalSessionState, impl Drop_for_OriginalSessionState.

#[allow(unused_imports)]
use super::*;

impl OriginalSessionLayout {
    pub(crate) fn new(
        g: OriginalSessionGeometry,
        cells: usize,
        k: usize,
        lo: i64,
        hi: i64,
        p: OriginalSessionKvPolicy,
    ) -> Result<Self> {
        g.validate()?;
        if cells == 0 || cells > i32::MAX as usize || k == 0 || k > 64 {
            return Err(Error::InvalidQwenShape);
        }
        let layer_lo = usize::try_from(lo.max(0)).map_err(|_| Error::InvalidSize)?;
        let layer_hi = if hi < 0 || hi as u64 > g.n_layers as u64 { g.n_layers } else { hi as usize };
        if layer_lo >= layer_hi || layer_hi > g.n_layers {
            return Err(Error::InvalidQwenShape);
        }
        let i = g.qsa_interval.max(1);
        let all_q = g.n_layers / g.qsa_interval;
        let qsa_ord0 = layer_lo / i;
        let qr = layer_hi / i - qsa_ord0;
        let qsa_alloc = qr.max(usize::from(all_q > 0));
        let gdn_ord0 = layer_lo - layer_lo / i;
        let gdn_alloc = (layer_hi - layer_lo).saturating_sub(qr);
        if add(qsa_ord0, qsa_alloc)? > all_q {
            return Err(Error::InvalidQwenShape);
        }
        let gp = g.gdn_parts()?;
        let gdn_bytes = sum16(&gp)?;
        let state = mul(gdn_alloc, g.state_bytes()?)?;
        let first = qsa_price(g, cells, p, true)?;
        let rest = qsa_price(g, cells, p, false)?;
        let qsa_bytes = if all_q > 0 { add(first.charge, mul(qsa_alloc - 1, rest.charge)?)? } else { 0 };
        let qb = g.qsa_scratch_charge(cells)?;
        let mp = g.moe_parts(k)?;
        let mb = sum16(&mp)?;
        let bb = g.block_charge()?;
        let hist = product(&[PLE_HIST, PLE_DIM, 4])?;
        let session_bytes = session_bytes(g, cells, k, lo, hi, p)?;
        let mut c = Cursor { base: 0, used: 0 };
        let ga = c.take(gdn_bytes, ALIGN)?;
        let gdn_state = c.take(state, ALIGN)?;
        let qsa_state_arena = c.take(qsa_bytes, ALIGN)?;
        let qa = c.take(qb, ALIGN)?;
        let mut qsa: Vec<Option<OriginalSessionQsaLayout>> = Vec::new();
        qsa.try_reserve_exact(all_q).map_err(|_| Error::HostAllocation)?;
        qsa.resize_with(all_q, || None);
        for j in 0..qsa_alloc {
            let offset = if j == 0 { 0 } else { add(first.charge, mul(j - 1, rest.charge)?)? };
            let price = if j == 0 { &first } else { &rest };
            let share = if j == 0 {
                None
            } else {
                let primary = qsa[qsa_ord0].as_ref().ok_or(Error::InvalidQwenShape)?;
                Some((primary.cos, primary.sin))
            };
            qsa[qsa_ord0 + j] =
                Some(qsa_carve(g, cells, p, qsa_ord0 + j, qsa_state_arena.at(offset, price.charge)?, price, share)?);
        }
        let ma = c.take(mb, ALIGN)?;
        let ba = c.take(bb, ALIGN)?;
        let ple_hist = c.take(hist, ALIGN)?;
        if c.used > session_bytes {
            return Err(Error::InvalidSize);
        }
        let block = parts(ba, g.block_parts()?)?;
        let gr = parts(block[7], g.gr_parts()?)?;
        Ok(Self {
            geometry: g,
            policy: p,
            max_cells: cells,
            k,
            layer_lo,
            layer_hi,
            qsa_ord0,
            qsa_alloc,
            gdn_ord0,
            gdn_alloc,
            session_bytes,
            init_used: c.used,
            gdn: parts(ga, gp)?,
            gdn_state,
            qsa_state_arena,
            qsa,
            qsa_buffers: parts(qa, g.qsa_scratch_parts(cells)?)?,
            moe: parts(ma, mp)?,
            block,
            gr,
            ple_hist,
        })
    }
    pub(crate) fn gdn_point_at(&self, layer: usize) -> Result<Option<(OriginalSessionSpan, OriginalSessionSpan)>> {
        if layer < self.layer_lo || layer >= self.layer_hi {
            return Err(Error::InvalidQwenShape);
        }
        let g = self.geometry;
        if layer % g.qsa_interval == g.qsa_interval - 1 {
            return Ok(None);
        }
        let ordinal = layer - layer / g.qsa_interval;
        let local = ordinal.checked_sub(self.gdn_ord0).ok_or(Error::InvalidQwenShape)?;
        if local >= self.gdn_alloc {
            return Err(Error::InvalidQwenShape);
        }
        let off = mul(local, g.state_bytes()?)?;
        Ok(Some((
            self.gdn_state.at(off, g.recurrence_bytes()?)?,
            self.gdn_state.at(add(off, g.recurrence_bytes()?)?, g.history_bytes()?)?,
        )))
    }
    pub(crate) fn qsa_primary(&self) -> Result<&OriginalSessionQsaLayout> {
        self.qsa.get(self.qsa_ord0).and_then(Option::as_ref).ok_or(Error::UnsupportedQwenOperation)
    }
}
impl<'ctx> OriginalSessionState<'ctx> {
    pub(crate) fn session_init_carve(
        context: &'ctx Context<'ctx>,
        arena: Rc<DeviceBuffer<'ctx>>,
        layout: OriginalSessionLayout,
    ) -> Result<Self> {
        if !std::ptr::eq(context, arena.context) {
            return Err(Error::ContextMismatch);
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if arena.len() < layout.session_bytes {
            return Err(Error::ShapeMismatch { expected: layout.session_bytes, actual: arena.len() });
        }
        arena.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(arena.len(), 256)?;
        // Original init returns 0 for streamed hybrid before host construction.
        if layout.qsa_alloc > 0 && layout.policy.hybrid && layout.qsa_primary()?.mode == 1 {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(Self {
            context,
            arena: Some(arena),
            layout,
            ple_prev: [-1, -1],
            ple_token: -1,
            released: false,
            registry_uncertain: false,
        })
    }
    pub(crate) fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.released || c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.registry_uncertain {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.arena.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned).map(|_| ())
    }
    pub(crate) fn layout(&self) -> &OriginalSessionLayout {
        &self.layout
    }
    pub(crate) fn with_carved_arena<T>(
        &self,
        c: &Context<'_>,
        f: impl FnOnce(&DeviceBuffer<'ctx>, &OriginalSessionLayout) -> Result<T>,
    ) -> Result<T> {
        self.validate_context(c)?;
        f(self.arena.as_ref().ok_or(Error::ContextPoisoned)?, &self.layout)
    }
    /// Root's exact table builder/upload/rope_table_set dependency must execute
    /// before returning Ok. This is a registry ownership hook, NOT finite proof.
    pub(crate) fn register_primary_rope(
        &mut self,
        register: impl FnOnce(&DeviceBuffer<'ctx>, OriginalSessionSpan, OriginalSessionSpan, usize) -> Result<()>,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        let q = self.layout.qsa_primary()?;
        if q.owns_rope {
            return Err(Error::InvalidQwenShape);
        }
        let cos = q.cos;
        let sin = q.sin;
        self.registry_uncertain = true;
        register(self.arena.as_ref().ok_or(Error::ContextPoisoned)?, cos, sin, self.layout.max_cells)?;
        self.registry_uncertain = false;
        self.layout.qsa[self.layout.qsa_ord0].as_mut().ok_or(Error::InvalidQwenShape)?.owns_rope = true;
        Ok(())
    }
    /// Exact session_release global-array index order is j, NOT ord0+j.
    /// Root must resolve the Original nonzero-stage registry bug explicitly.
    /// No allocation is freed by this call; release registry BEFORE freeing arena.
    pub(crate) fn session_release(
        &mut self,
        mut release: impl FnMut(&DeviceBuffer<'ctx>, OriginalSessionSpan) -> Result<()>,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        let arena = self.arena.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut result = Ok(());
        for j in 0..self.layout.qsa_alloc {
            if let Some(q) = self.layout.qsa.get_mut(j).and_then(Option::as_mut) {
                if q.owns_rope {
                    let r = release(arena, q.cos);
                    if r.is_ok() {
                        q.owns_rope = false;
                    }
                    result = combine(result, r);
                }
            }
        }
        result
    }
    /// Frees only Rust pointer-array ownership; arena is caller/model-owned Rc.
    /// Registered tables must already have been released, including stage primary.
    pub(crate) fn close(mut self) -> Result<()> {
        self.validate_context(self.context)?;
        if self.registry_uncertain || self.layout.qsa.iter().flatten().any(|q| q.owns_rope) {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.released = true;
        self.arena.take();
        Ok(())
    }
}
impl Drop for OriginalSessionState<'_> {
    fn drop(&mut self) {
        // No fake unregister on Drop. If registry still names this arena (or Context
        // is uncertain), retain the actual allocation instead of dangling table refs.
        if self.registry_uncertain
            || self.context.is_poisoned()
            || self.layout.qsa.iter().flatten().any(|q| q.owns_rope)
        {
            if let Some(a) = self.arena.take() {
                std::mem::forget(a)
            }
        }
    }
}
