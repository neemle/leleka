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

/// A byte range of session state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginalRegion {
    /// Every owned GDN layer's recurrence then convolution history.
    Gdn,
    /// The PLE history window.
    PleHist,
    Idx { owned: usize, kind: OriginalIdxKind },
    /// `resident` selects the VRAM slots over the authoritative copy.
    Kv { layer: OriginalKvLayer, pool: OriginalKvPool, resident: bool },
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
    fn read(&mut self, layer: OriginalKvLayer, pool: OriginalKvPool, resident: bool, offset: usize, dst: &mut [u8]) -> Result<()>;
    fn write(&mut self, layer: OriginalKvLayer, pool: OriginalKvPool, resident: bool, offset: usize, src: &[u8]) -> Result<()>;
    /// `kv_stream_reset` on a streamed layer's device map.
    fn reset_stream_map(&mut self, owned: usize) -> Result<()>;
    /// `kv_ring_restore` of host blocks `[begin, end)` into a ring's slots.
    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, begin: i64, end: i64, slots: i64) -> Result<()>;
}

/// Byte access to one session's state, in the runtime's vocabulary.
pub trait OriginalSessionBytes {
    fn read(&mut self, region: OriginalRegion, offset: usize, dst: &mut [u8]) -> Result<()>;
    fn write(&mut self, region: OriginalRegion, offset: usize, src: &[u8]) -> Result<()>;
    fn synchronize(&mut self) -> Result<()>;
    fn set_ple_prev(&mut self, prev: [i32; 2]);
    fn reset_stream_map(&mut self, owned: usize) -> Result<()>;
    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, begin: i64, end: i64, slots: i64) -> Result<()>;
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
    Some(match pool {
        Pooled => "idx_pooled",
        K if q.kv_hybrid || (q.kv_int8 && !q.kv_q4) => "k_q",
        K if q.kv_q4 => "k_q4",
        K => "k_pool",
        V if q.kv_hybrid || q.kv_q4 => "v_q4",
        V if q.kv_int8 => "v_q",
        V => "v_pool",
        KScale if q.kv_hybrid || q.kv_int8 => "k_scale",
        VScale if q.kv_int8 && !q.kv_hybrid && !q.kv_q4 => "v_scale",
        KScale | VScale => return None,
    })
}

impl OriginalSessionLayout {
    /// Facts for snapshot validation. Pure: reads the layout only.
    pub(crate) fn conversation_facts(&self) -> OriginalSessionFacts {
        let g = self.geometry;
        let qsa = (0..self.qsa_alloc)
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
            .collect();
        OriginalSessionFacts {
            geometry: OriginalGeometryFacts {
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
            },
            max_cells: self.max_cells,
            layer_lo: self.layer_lo,
            layer_hi: self.layer_hi,
            qsa_ord0: self.qsa_ord0,
            qsa_alloc: self.qsa_alloc,
            gdn_alloc: self.gdn_alloc,
            gdn_state_bytes: self.gdn_state.bytes,
            ple_hist_bytes: self.ple_hist.bytes,
            qsa,
        }
    }

    /// The arena span of a region, or `None` when the bytes live outside the
    /// arena (the authoritative host copy of a streamed layer, the drafter).
    pub(crate) fn conversation_span(&self, region: OriginalRegion) -> Result<Option<OriginalSessionSpan>> {
        match region {
            OriginalRegion::Gdn => Ok(Some(self.gdn_state)),
            OriginalRegion::PleHist => Ok(Some(self.ple_hist)),
            OriginalRegion::Idx { owned, kind } => {
                let q = self.owned_qsa(owned)?;
                let name = match kind {
                    OriginalIdxKind::Tail => "idx_tail",
                    OriginalIdxKind::Dead => "idx_dead",
                    OriginalIdxKind::BlockPos => "idx_block_pos",
                };
                q.span(name).map(Some)
            }
            OriginalRegion::Kv { layer: OriginalKvLayer::Draft, .. } => Ok(None),
            OriginalRegion::Kv { layer: OriginalKvLayer::Owned(owned), pool, resident } => {
                let q = self.owned_qsa(owned)?;
                // A streamed layer's authoritative K/V lives in mapped host
                // memory; its arena pools are the replaceable VRAM slots.
                if q.mode != 0 && pool != OriginalKvPool::Pooled && !resident {
                    return Ok(None);
                }
                let name = region_name(q, pool).ok_or(Error::InvalidQwenShape)?;
                q.span(name).map(Some)
            }
        }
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

    fn restore_ring(&mut self, layer: OriginalKvLayer, format: i32, begin: i64, end: i64, slots: i64) -> Result<()> {
        self.state.validate_context(self.context)?;
        self.host.restore_ring(layer, format, begin, end, slots)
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
mod tests {
    use super::super::{OriginalSessionGeometry, OriginalSessionKvPolicy, OriginalSessionLayout};
    use super::*;

    fn policy() -> OriginalSessionKvPolicy {
        OriginalSessionKvPolicy {
            resident_cells: 0,
            main_off: false,
            ring_off: false,
            ring_cells: 0,
            without_key: false,
            int8: true,
            int8_rotate: false,
            q4: false,
            hybrid: false,
        }
    }

    // The Original geometry's running-state sizes, pinned against the
    // compiled C++ `conversation_state_sizes` (golden/state_golden.json:
    // whole = [117669888, 368640, 1536, 512, 4]).
    #[test]
    fn running_state_regions_match_the_original_conversation_sizes() {
        let layout =
            OriginalSessionLayout::new(OriginalSessionGeometry::original(), 4096, 10, 0, -1, policy()).unwrap();
        let facts = layout.conversation_facts();
        assert_eq!((facts.qsa_alloc, facts.gdn_alloc), (12, 36));
        assert_eq!(facts.gdn_state_bytes, 117_669_888);
        assert_eq!(facts.ple_hist_bytes, 368_640);
        assert_eq!(facts.qsa.len(), 12);
        for (j, q) in facts.qsa.iter().enumerate() {
            let span = |kind| layout.conversation_span(OriginalRegion::Idx { owned: j, kind }).unwrap().unwrap();
            assert_eq!(span(OriginalIdxKind::Tail).bytes, 1536);
            assert_eq!(span(OriginalIdxKind::Dead).bytes, 512);
            assert_eq!(span(OriginalIdxKind::BlockPos).bytes, 4);
            assert!(q.has("idx_pooled") && q.has("page_table"));
        }
    }

    #[test]
    fn kv_regions_follow_the_state_format_and_streaming_mode() {
        let layout =
            OriginalSessionLayout::new(OriginalSessionGeometry::original(), 4096, 10, 0, -1, policy()).unwrap();
        let kv = |pool, resident| {
            layout.conversation_span(OriginalRegion::Kv { layer: OriginalKvLayer::Owned(0), pool, resident })
        };
        // INT8, resident: K/V codes and both scale pools are arena spans.
        for pool in [OriginalKvPool::K, OriginalKvPool::V, OriginalKvPool::KScale, OriginalKvPool::VScale, OriginalKvPool::Pooled] {
            assert!(kv(pool, false).unwrap().is_some(), "{pool:?}");
        }
        // The drafter's K/V is never in the session arena.
        assert_eq!(
            layout
                .conversation_span(OriginalRegion::Kv {
                    layer: OriginalKvLayer::Draft,
                    pool: OriginalKvPool::K,
                    resident: false
                })
                .unwrap(),
            None
        );
        // Out-of-range owned layer is refused.
        assert!(layout.conversation_span(OriginalRegion::Idx { owned: 12, kind: OriginalIdxKind::Tail }).is_err());
        // Every span lies inside the session.
        for j in 0..12 {
            for pool in [OriginalKvPool::K, OriginalKvPool::V, OriginalKvPool::Pooled] {
                let s = layout
                    .conversation_span(OriginalRegion::Kv { layer: OriginalKvLayer::Owned(j), pool, resident: false })
                    .unwrap()
                    .unwrap();
                assert!(s.end().unwrap() <= layout.session_bytes);
            }
        }
    }
}
