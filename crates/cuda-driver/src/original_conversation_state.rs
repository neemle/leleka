//! Source-level binding of conversation snapshots (`core/conversation_*.cpp`)
//! to the Original session owners: the carved session arena of
//! `original_session_state.rs` (GDN recurrence, PLE history, QSA indexer state,
//! resident K/V pools), the authoritative mapped-host K/V of streamed layers
//! and the MTP drafter's ring.
//!
//! It owns no policy. The runtime's `conversation` module decides what to
//! park and restore; this module only answers "where are these bytes" and
//! moves them, in the same region vocabulary the runtime's `StateMemory` uses.
//! Everything that lives in the session arena is read and written here through
//! checked sub-spans; everything that lives in mapped host memory is delegated
//! to [`OriginalHostKv`], implemented by the owner of that memory (it holds the
//! `MappedHost` handles returned by `initialize_qsa`).
//!
//! No state is acknowledged from metadata: a region is only readable or
//! writable through the actual arena or the actual host owner.

use super::{OriginalSessionLayout, OriginalSessionQsaLayout, OriginalSessionSpan, OriginalSessionState};
use crate::{Context, Error, Result};

// ---- plain data and traits: no CUDA types below until `OriginalSessionLayout` (begin)

/// A K/V payload of one layer, in `ConversationKv` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginalKvPool {
    K,
    V,
    KScale,
    VScale,
    Pooled,
}

/// Per-owned-layer indexer running state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginalIdxKind {
    Tail,
    Dead,
    BlockPos,
}

/// A layer whose K/V a snapshot moves: the `n`-th QSA state this session
/// owns, or the MTP drafter's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginalKvLayer {
    Owned(usize),
    Draft,
}

/// The host blocks `[begin, end)` of a drafter ring and the number of ring slots they land in (`block % slots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OriginalRingBlocks {
    pub begin: i64,
    pub end: i64,
    pub slots: i64,
}

/// A byte range of session state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginalRegion {
    /// Every owned GDN layer's recurrence then convolution history.
    Gdn,
    /// The PLE history window.
    PleHist,
    Idx {
        owned: usize,
        kind: OriginalIdxKind,
    },
    /// `resident` selects the VRAM slots over the authoritative copy.
    Kv {
        layer: OriginalKvLayer,
        pool: OriginalKvPool,
        resident: bool,
    },
}

/// The model geometry fields the session layout knows. `ssm_k_heads` is not
/// part of the layout; the pinned model has 16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalGeometryFacts {
    pub n_embd: usize,
    pub n_layers: usize,
    pub qsa_interval: usize,
    pub state_size: usize,
    pub value_heads: usize,
    pub conv_width: usize,
    pub conv_channels: usize,
    pub value_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub experts: usize,
    pub n_ff: usize,
}

/// What snapshot validation needs to know about one QSA state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalQsaFacts {
    pub ordinal: usize,
    /// 0 resident, 1 streamed (authoritative copy in mapped host memory),
    /// 2 ring.
    pub mode: u8,
    pub pages: usize,
    pub slots: usize,
    pub pooled_rows: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub kv_hybrid: bool,
    pub kv_rotate: bool,
    pub without_key: bool,
    /// Names of the carved regions this state owns (`k_pool`, `idx_tail`, ...).
    pub regions: Vec<&'static str>,
    /// Bytes of the authoritative mapped host copy (0 when resident).
    pub host_kv_bytes: usize,
}

impl OriginalQsaFacts {
    pub fn has(&self, name: &str) -> bool {
        self.regions.contains(&name)
    }
}

/// The session fields conversation snapshots read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OriginalSessionFacts {
    pub geometry: OriginalGeometryFacts,
    pub max_cells: usize,
    pub layer_lo: usize,
    pub layer_hi: usize,
    pub qsa_ord0: usize,
    pub qsa_alloc: usize,
    pub gdn_alloc: usize,
    pub gdn_state_bytes: usize,
    pub ple_hist_bytes: usize,
    /// The owned QSA states, in ordinal order (`qsa_ord0 .. qsa_ord0 + qsa_alloc`).
    pub qsa: Vec<OriginalQsaFacts>,
}

/// Authoritative mapped-host K/V and the drafter ring: memory the session
/// arena does not contain. Implemented by the owner of those allocations.
pub trait OriginalHostKv {
    fn read(
        &mut self,
        layer: OriginalKvLayer,
        pool: OriginalKvPool,
        resident: bool,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<()>;
    fn write(
        &mut self,
        layer: OriginalKvLayer,
        pool: OriginalKvPool,
        resident: bool,
        offset: usize,
        src: &[u8],
    ) -> Result<()>;
    /// `kv_stream_reset` on a streamed layer's device map.
    fn reset_stream_map(&mut self, owned: usize) -> Result<()>;
    /// `kv_ring_restore` of host blocks `[begin, end)` into a ring's slots.
    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, blocks: OriginalRingBlocks) -> Result<()>;
}

/// Byte access to one session's state, in the runtime's vocabulary.
pub trait OriginalSessionBytes {
    fn read(&mut self, region: OriginalRegion, offset: usize, dst: &mut [u8]) -> Result<()>;
    fn write(&mut self, region: OriginalRegion, offset: usize, src: &[u8]) -> Result<()>;
    fn synchronize(&mut self) -> Result<()>;
    fn set_ple_prev(&mut self, prev: [i32; 2]);
    fn reset_stream_map(&mut self, owned: usize) -> Result<()>;
    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, blocks: OriginalRingBlocks) -> Result<()>;
}

/// Session lifecycle operations beyond raw bytes, supplied by the serving owner.
pub trait OriginalSessionControl {
    /// `session_zero` plus stream synchronisation.
    fn zero_session(&mut self) -> Result<()>;
    /// `mtp.kv_restore(resume)`.
    fn restore_draft(&mut self, resume: usize) -> Result<()>;
    /// `cvec_set_enabled`.
    fn set_steering(&mut self, enabled: bool);
}

// ---- plain data and traits (end)

fn region_name(q: &OriginalSessionQsaLayout, pool: OriginalKvPool) -> Option<&'static str> {
    use OriginalKvPool::*;
    match pool {
        Pooled => Some("idx_pooled"),
        K => Some(k_region(q)),
        V => Some(v_region(q)),
        KScale => (q.kv_hybrid || q.kv_int8).then_some("k_scale"),
        VScale => (q.kv_int8 && !q.kv_hybrid && !q.kv_q4).then_some("v_scale"),
    }
}
fn k_region(q: &OriginalSessionQsaLayout) -> &'static str {
    if q.kv_hybrid || (q.kv_int8 && !q.kv_q4) {
        "k_q"
    } else if q.kv_q4 {
        "k_q4"
    } else {
        "k_pool"
    }
}
fn v_region(q: &OriginalSessionQsaLayout) -> &'static str {
    if q.kv_hybrid || q.kv_q4 {
        "v_q4"
    } else if q.kv_int8 {
        "v_q"
    } else {
        "v_pool"
    }
}

impl OriginalSessionLayout {
    /// Facts for snapshot validation. Pure: reads the layout only.
    pub(crate) fn conversation_facts(&self) -> OriginalSessionFacts {
        OriginalSessionFacts {
            geometry: self.geometry_facts(),
            max_cells: self.max_cells,
            layer_lo: self.layer_lo,
            layer_hi: self.layer_hi,
            qsa_ord0: self.qsa_ord0,
            qsa_alloc: self.qsa_alloc,
            gdn_alloc: self.gdn_alloc,
            gdn_state_bytes: self.gdn_state.bytes,
            ple_hist_bytes: self.ple_hist.bytes,
            qsa: self.qsa_facts(),
        }
    }
    fn geometry_facts(&self) -> OriginalGeometryFacts {
        let g = self.geometry;
        OriginalGeometryFacts {
            n_embd: g.n_embd,
            n_layers: g.n_layers,
            qsa_interval: g.qsa_interval,
            state_size: g.state_size,
            value_heads: g.value_heads,
            conv_width: g.conv_width,
            conv_channels: g.conv_channels,
            value_dim: g.value_dim,
            heads: g.heads,
            kv_heads: g.kv_heads,
            head_dim: g.head_dim,
            index_heads: g.index_heads,
            index_dim: g.index_dim,
            hc: g.hc,
            hc_lr: g.hc_lr,
            experts: g.experts,
            n_ff: g.n_ff,
        }
    }
    fn qsa_facts(&self) -> Vec<OriginalQsaFacts> {
        (0..self.qsa_alloc)
            .filter_map(|j| self.qsa.get(self.qsa_ord0 + j).and_then(Option::as_ref))
            .map(|q| OriginalQsaFacts {
                ordinal: q.ordinal,
                mode: q.mode,
                pages: q.pages,
                slots: q.slots,
                pooled_rows: q.pooled_rows,
                kv_int8: q.kv_int8,
                kv_q4: q.kv_q4,
                kv_hybrid: q.kv_hybrid,
                kv_rotate: q.kv_rotate,
                without_key: self.policy.without_key && q.kv_int8,
                regions: q.regions.iter().map(|(name, _)| *name).collect(),
                host_kv_bytes: q.host_kv_bytes,
            })
            .collect()
    }

    /// The arena span of a region, or `None` when the bytes live outside the
    /// arena (the authoritative host copy of a streamed layer, the drafter).
    pub(crate) fn conversation_span(&self, region: OriginalRegion) -> Result<Option<OriginalSessionSpan>> {
        match region {
            OriginalRegion::Gdn => Ok(Some(self.gdn_state)),
            OriginalRegion::PleHist => Ok(Some(self.ple_hist)),
            OriginalRegion::Idx { owned, kind } => self.idx_span(owned, kind),
            OriginalRegion::Kv { layer: OriginalKvLayer::Draft, .. } => Ok(None),
            OriginalRegion::Kv { layer: OriginalKvLayer::Owned(owned), pool, resident } => {
                self.kv_span(owned, pool, resident)
            }
        }
    }
    fn idx_span(&self, owned: usize, kind: OriginalIdxKind) -> Result<Option<OriginalSessionSpan>> {
        let q = self.owned_qsa(owned)?;
        let name = match kind {
            OriginalIdxKind::Tail => "idx_tail",
            OriginalIdxKind::Dead => "idx_dead",
            OriginalIdxKind::BlockPos => "idx_block_pos",
        };
        q.span(name).map(Some)
    }
    fn kv_span(&self, owned: usize, pool: OriginalKvPool, resident: bool) -> Result<Option<OriginalSessionSpan>> {
        let q = self.owned_qsa(owned)?;
        // A streamed layer's authoritative K/V lives in mapped host
        // memory; its arena pools are the replaceable VRAM slots.
        if q.mode != 0 && pool != OriginalKvPool::Pooled && !resident {
            return Ok(None);
        }
        let name = region_name(q, pool).ok_or(Error::InvalidQwenShape)?;
        q.span(name).map(Some)
    }

    fn owned_qsa(&self, owned: usize) -> Result<&OriginalSessionQsaLayout> {
        if owned >= self.qsa_alloc {
            return Err(Error::InvalidQwenShape);
        }
        let ordinal = self.qsa_ord0.checked_add(owned).ok_or(Error::InvalidSize)?;
        self.qsa.get(ordinal).and_then(Option::as_ref).ok_or(Error::InvalidQwenShape)
    }
}

/// Session arena plus host owner, as one [`OriginalSessionBytes`].
pub(crate) struct OriginalConversationAccess<'a, 'ctx, H: OriginalHostKv> {
    pub(crate) state: &'a mut OriginalSessionState<'ctx>,
    pub(crate) context: &'a Context<'ctx>,
    pub(crate) host: &'a mut H,
}

fn checked_range(span: OriginalSessionSpan, offset: usize, len: usize) -> Result<usize> {
    let end = offset.checked_add(len).ok_or(Error::InvalidSize)?;
    if len == 0 || end > span.bytes {
        return Err(Error::InvalidSize);
    }
    span.offset.checked_add(offset).ok_or(Error::InvalidSize)
}

impl<H: OriginalHostKv> OriginalSessionBytes for OriginalConversationAccess<'_, '_, H> {
    fn read(&mut self, region: OriginalRegion, offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let span = self.state.with_carved_arena(self.context, |_, layout| layout.conversation_span(region))?;
        match span {
            Some(span) => {
                let at = checked_range(span, offset, dst.len())?;
                self.state.with_carved_arena(self.context, |arena, _| arena.copy_to_range(at, dst))
            }
            None => match region {
                OriginalRegion::Kv { layer, pool, resident } => self.host.read(layer, pool, resident, offset, dst),
                _ => Err(Error::InvalidQwenShape),
            },
        }
    }

    fn write(&mut self, region: OriginalRegion, offset: usize, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let span = self.state.with_carved_arena(self.context, |_, layout| layout.conversation_span(region))?;
        match span {
            Some(span) => {
                let at = checked_range(span, offset, src.len())?;
                // `with_carved_arena` hands out a shared borrow of the arena;
                // `copy_from_range` needs the exclusive one the owner keeps.
                self.state.write_arena(self.context, at, src)
            }
            None => match region {
                OriginalRegion::Kv { layer, pool, resident } => self.host.write(layer, pool, resident, offset, src),
                _ => Err(Error::InvalidQwenShape),
            },
        }
    }

    fn synchronize(&mut self) -> Result<()> {
        self.state.validate_context(self.context)?;
        self.context.synchronize()
    }

    fn set_ple_prev(&mut self, prev: [i32; 2]) {
        self.state.ple_prev = prev;
    }

    fn reset_stream_map(&mut self, owned: usize) -> Result<()> {
        self.state.validate_context(self.context)?;
        self.host.reset_stream_map(owned)
    }

    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, blocks: OriginalRingBlocks) -> Result<()> {
        self.state.validate_context(self.context)?;
        self.host.restore_ring(layer, format, blocks)
    }
}

impl<'ctx> OriginalSessionState<'ctx> {
    /// Exclusive arena write at an absolute arena offset. The arena is an
    /// `Rc<DeviceBuffer>` the owner shares only with itself for reads, so the
    /// write goes through a fresh exclusive handle check.
    pub(crate) fn write_arena(&self, c: &Context<'_>, offset: usize, src: &[u8]) -> Result<()> {
        self.validate_context(c)?;
        self.arena.as_ref().ok_or(Error::ContextPoisoned)?.copy_from_range_shared(offset, src)
    }
}

#[cfg(test)]
#[path = "original_conversation_state/tests.rs"]
mod tests;
