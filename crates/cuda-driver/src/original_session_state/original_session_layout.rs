//! Methods of `OriginalSessionLayout`: `new`, `gdn_point_at`, `gdn_local_index`, `gdn_point_spans` and 1 more.
//! Methods of `OriginalSessionState`: `session_init_carve`, `validate_context`, `layout`, `with_carved_arena` and 3 ...

use super::{
    ALIGN, Context, Cursor, DeviceBuffer, Error, OriginalLayerBounds, OriginalSessionGeometry, OriginalSessionKvPolicy,
    OriginalSessionLayout, OriginalSessionQsaLayout, OriginalSessionShape, OriginalSessionSpan, OriginalSessionState,
    PLE_DIM, PLE_HIST, QsaPrice, Rc, Result, add, combine, mul, parts, product, qsa_carve, qsa_price, session_bytes,
    sum16,
};

mod new_phases;
use new_phases::Request;

impl OriginalSessionLayout {
    pub(crate) fn new(
        g: OriginalSessionGeometry,
        cells: usize,
        k: usize,
        layers: OriginalLayerBounds,
        p: OriginalSessionKvPolicy,
    ) -> Result<Self> {
        let r = Request { g, cells, k, bounds: (layers.lo, layers.hi), p };
        r.check()?;
        let layers = r.layer_range()?;
        let split = r.split(layers)?;
        let sizes = r.sizes(&split)?;
        let carved = r.carve(&split, &sizes)?;
        r.assemble((layers, &split, &sizes), carved)
    }
    pub(crate) fn gdn_point_at(&self, layer: usize) -> Result<Option<(OriginalSessionSpan, OriginalSessionSpan)>> {
        match self.gdn_local_index(layer)? {
            Some(local) => self.gdn_point_spans(local).map(Some),
            None => Ok(None),
        }
    }
    /// The index of GDN `layer` among the layers this session holds (`None` for a QSA layer).
    fn gdn_local_index(&self, layer: usize) -> Result<Option<usize>> {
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
        Ok(Some(local))
    }
    fn gdn_point_spans(&self, local: usize) -> Result<(OriginalSessionSpan, OriginalSessionSpan)> {
        let g = self.geometry;
        let off = mul(local, g.state_bytes()?)?;
        Ok((
            self.gdn_state.at(off, g.recurrence_bytes()?)?,
            self.gdn_state.at(add(off, g.recurrence_bytes()?)?, g.history_bytes()?)?,
        ))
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
