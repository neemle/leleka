//! Literal `qsa_state_init` / `qsa_state_zero` sequencing from
//! `core/layer.cpp` and `core/session.cpp`.
//!
//! This child owns no raw CUDA pointer.  The only selectable implementation of
//! `OriginalQsaInitBackend` must hold real device and mapped-host allocations
//! until session release.  It cannot acknowledge an operation from metadata or
//! a host shadow copy.  The trait keeps the original failure boundary visible:
//! a failed pinned allocation leaves session initialization failed, and no
//! cache/index state can be published.

use super::{
    OriginalRopeScaling, OriginalRopeTable, OriginalSessionQsaLayout, OriginalSessionSpan, OriginalSessionState,
};
use crate::{Error, Result};

/// Opaque RAII mapped-host owner. The backend decides its concrete driver type;
/// callers cannot provide an address or emulate mapped residency with a Vec.
pub(crate) trait OriginalQsaInitBackend {
    type MappedHost;

    /// H2D copy into the actual session arena span.
    fn upload(&mut self, destination: OriginalSessionSpan, bytes: &[u8]) -> Result<()>;
    /// `cudaHostAlloc(Mapped | Portable)` followed by a device alias lookup.
    fn mapped_host(&mut self, bytes: usize) -> Result<Self::MappedHost>;
    /// Writes exactly one host mapped u32/i32 item after allocation.
    fn mapped_write_i32(&mut self, owner: &mut Self::MappedHost, index: usize, value: i32) -> Result<()>;
    /// Source `kv_stream_reset` / `kv_ring_table` dispatches on the actual
    /// device map/table, never a CPU representation.
    fn reset_stream_map(&mut self, layout: &OriginalSessionQsaLayout) -> Result<()>;
    fn install_ring_table(&mut self, table: OriginalSessionSpan, pages: usize, slots: usize) -> Result<()>;
    /// Device zero on one actual span, queued on the session initialization stream.
    fn zero_device(&mut self, span: OriginalSessionSpan) -> Result<()>;
    /// `rope_table_set`; called only for native n_rot==64 primary tables.
    fn register_native_rope(
        &mut self,
        cos: OriginalSessionSpan,
        sin: OriginalSessionSpan,
        positions: usize,
        scaling: OriginalRopeScaling,
    ) -> Result<()>;
    /// Literal final `cudaDeviceSynchronize` after table/map initialization.
    fn synchronize(&mut self) -> Result<()>;
}

/// Holds every mapped owner returned by the backend. This is intentionally
/// separate from the device arena: the original has two small mapped buffers
/// per QSA state and, in resident/streamed mode, one authoritative mapped KV
/// block per state.
pub(crate) struct OriginalQsaInitResources<M> {
    pub(crate) host_step: M,
    pub(crate) host_pos: M,
    pub(crate) host_kv: Option<M>,
}

fn bytes_i32(values: &[i32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(values.len() * 4);
    for value in values {
        result.extend_from_slice(&value.to_le_bytes());
    }
    result
}

fn bytes_f32(values: &[f32]) -> Vec<u8> {
    let mut result = Vec::with_capacity(values.len() * 4);
    for value in values {
        result.extend_from_slice(&value.to_ne_bytes());
    }
    result
}

fn zero_spans(layout: &OriginalSessionQsaLayout) -> Result<Vec<OriginalSessionSpan>> {
    let mut out = Vec::new();
    out.try_reserve_exact(9).map_err(|_| Error::HostAllocation)?;
    for name in
        ["k_q", "k_scale", "v_q4", "k_q4", "v_q", "v_scale", "k_pool", "v_pool", "idx_tail", "idx_dead", "idx_pooled"]
    {
        if let Ok(span) = layout.span(name) {
            out.push(span);
        }
    }
    Ok(out)
}

/// Exactly two mandatory mapped allocations, then initialized host_step[kStepCount]=0; the authoritative KV block
/// only for the resident and streamed modes.
fn mapped_hosts<B: OriginalQsaInitBackend>(
    backend: &mut B,
    layout: &OriginalSessionQsaLayout,
) -> Result<(B::MappedHost, B::MappedHost, Option<B::MappedHost>)> {
    let mut host_step = backend.mapped_host(layout.host_step_bytes)?;
    let host_pos = backend.mapped_host(layout.host_position_bytes)?;
    backend.mapped_write_i32(&mut host_step, 4, 0)?;
    let host_kv = if layout.mode != 0 { Some(backend.mapped_host(layout.host_kv_bytes)?) } else { None };
    Ok((host_step, host_pos, host_kv))
}

/// The page table (or stream map) of the state's KV mode.
fn init_page_table<B: OriginalQsaInitBackend>(backend: &mut B, layout: &OriginalSessionQsaLayout) -> Result<()> {
    match layout.mode {
        0 => upload_identity_page_table(backend, layout),
        1 => backend.reset_stream_map(layout),
        2 => backend.install_ring_table(layout.span("page_table")?, layout.pages, layout.slots),
        _ => Err(Error::InvalidQwenShape),
    }
}

fn upload_identity_page_table<B: OriginalQsaInitBackend>(
    backend: &mut B,
    layout: &OriginalSessionQsaLayout,
) -> Result<()> {
    let mut identity = Vec::new();
    identity.try_reserve_exact(layout.pages).map_err(|_| Error::HostAllocation)?;
    for page in 0..layout.pages {
        identity.push(i32::try_from(page).map_err(|_| Error::InvalidSize)?);
    }
    backend.upload(layout.span("page_table")?, &bytes_i32(&identity))
}

/// How the QSA RoPE tables are built: the rotated dimension count and the scaling.
#[derive(Clone, Copy)]
struct OriginalRopeSetup {
    n_rot: usize,
    scaling: OriginalRopeScaling,
}

impl<'ctx> OriginalSessionState<'ctx> {
    /// Initializes one pre-carved QSA state, preserving source order. `primary`
    /// has `owns_rope`; all later states share its exact two device spans.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn initialize_qsa<B: OriginalQsaInitBackend>(
        &mut self,
        backend: &mut B,
        ordinal: usize,
        n_rot: usize,
        scaling: OriginalRopeScaling,
    ) -> Result<OriginalQsaInitResources<B::MappedHost>> {
        self.validate_context(self.context)?;
        let layout = self.checked_qsa_layout(ordinal, n_rot)?;
        let (host_step, host_pos, host_kv) = mapped_hosts(backend, &layout)?;
        self.init_rope(backend, ordinal, &layout, OriginalRopeSetup { n_rot, scaling })?;
        init_page_table(backend, &layout)?;
        backend.synchronize()?;
        Ok(OriginalQsaInitResources { host_step, host_pos, host_kv })
    }

    fn checked_qsa_layout(&self, ordinal: usize, n_rot: usize) -> Result<OriginalSessionQsaLayout> {
        let primary_ordinal = self.layout.qsa_ord0;
        let layout = self.layout.qsa.get(ordinal).and_then(Option::as_ref).ok_or(Error::InvalidQwenShape)?.clone();
        if ordinal < primary_ordinal
            || ordinal >= primary_ordinal + self.layout.qsa_alloc
            || n_rot != 64
            || layout.host_step_bytes != 20
        {
            return Err(Error::InvalidQwenShape);
        }
        // Source rejects K8V4 with resident streaming before host allocation.
        if layout.kv_hybrid && layout.mode == 1 {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(layout)
    }

    /// The primary state builds and uploads the RoPE tables; every later state shares its exact two device spans.
    fn init_rope<B: OriginalQsaInitBackend>(
        &mut self,
        backend: &mut B,
        ordinal: usize,
        layout: &OriginalSessionQsaLayout,
        rope: OriginalRopeSetup,
    ) -> Result<()> {
        let OriginalRopeSetup { n_rot, scaling } = rope;
        if ordinal == self.layout.qsa_ord0 {
            self.upload_rope(backend, layout, n_rot, scaling)?;
            self.layout.qsa[ordinal].as_mut().ok_or(Error::InvalidQwenShape)?.owns_rope = true;
        } else {
            let primary = self.layout.qsa_primary()?;
            if layout.cos != primary.cos || layout.sin != primary.sin || !primary.owns_rope {
                return Err(Error::InvalidQwenShape);
            }
        }
        Ok(())
    }

    fn upload_rope<B: OriginalQsaInitBackend>(
        &self,
        backend: &mut B,
        layout: &OriginalSessionQsaLayout,
        n_rot: usize,
        scaling: OriginalRopeScaling,
    ) -> Result<()> {
        let table = OriginalRopeTable::build(n_rot, self.layout.max_cells, scaling)?;
        let upload = table.upload_plan(layout.cos, layout.sin)?;
        backend.upload(upload.cos, &bytes_f32(&table.cos))?;
        backend.upload(upload.sin, &bytes_f32(&table.sin))?;
        if upload.registry_required {
            backend.register_native_rope(upload.cos, upload.sin, self.layout.max_cells, scaling)?;
        }
        Ok(())
    }

    /// Literal QSA part of `session_zero`: K/V pools and the three indexer
    /// regions, plus a streaming map reset. It queues work only; its enclosing
    /// session initialization owns the cross-QSA final synchronization.
    pub(crate) fn zero_qsa<B: OriginalQsaInitBackend>(&self, backend: &mut B, ordinal: usize) -> Result<()> {
        self.validate_context(self.context)?;
        let layout = self.layout.qsa.get(ordinal).and_then(Option::as_ref).ok_or(Error::InvalidQwenShape)?;
        for span in zero_spans(layout)? {
            backend.zero_device(span)?;
        }
        if layout.mode == 1 {
            backend.reset_stream_map(layout)?;
        }
        Ok(())
    }
}
