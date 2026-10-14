//! Plain-data view of the pieces of `ModelGeometry`, `SessionState` and
//! `QsaState` that conversation snapshots depend on, plus the abstract device
//! memory the snapshot code moves bytes through.
//!
//! The Original passes raw device pointers around. Here a *descriptor*
//! records which pointers exist (the only thing validation looks at) and a
//! [`StateMemory`] resolves `(region, offset)` to the real bytes: a CUDA
//! owner in production, a host byte store in tests. No raw pointer or unsafe
//! code is involved.

use std::fmt;

/// Indexer block size (`qsa_real_shapes().idx_block`): one block per page.
pub const IDX_BLOCK: i64 = 4;
/// KV page size in cells (`qsa_real_shapes().page_size`).
pub const PAGE_SIZE: i64 = 4;
/// `NG_HIST`: PLE history rows, `(conv_kernel - 1) * ngram_size`.
pub const NG_HIST: u64 = 9;
/// `NG_HC_DIM`: `hc * n_embd`.
pub const NG_HC_DIM: u64 = 10240;
/// `sizeof(block_q4_0)`: fp16 scale plus 16 bytes of nibbles.
pub const Q4_0_BLOCK_BYTES: u64 = 18;
/// KV formats of the block movers (`KvFormat`).
pub const KV_F16: i32 = 0;
pub const KV_INT8: i32 = 1;
pub const KV_Q4: i32 = 2;
/// Hybrid K8V4 exists only inside snapshots; it never reaches a block mover.
pub const KV_HYBRID: i32 = 3;
pub const KV_VALUE_INT8: i32 = 4;
/// Added to the format of rotated INT8 K/V (`STRATA_KV_ROT=1`).
pub const KV_ROTATED: i32 = 16;

/// `ModelGeometry`: every field is a number a kernel depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelGeometry {
    pub n_embd: i64,
    pub n_layers: i64,
    pub qsa_interval: i64,
    pub ssm_state_size: i64,
    pub ssm_k_heads: i64,
    pub ssm_v_heads: i64,
    pub ssm_d_conv: i64,
    pub ssm_conv_channels: i64,
    pub ssm_value_dim: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim: i64,
    pub idx_q_heads: i64,
    pub idx_key_dim: i64,
    pub hc: i64,
    pub hc_lr: i64,
    pub n_expert: i64,
    pub n_ff: i64,
}

impl Default for ModelGeometry {
    /// The pinned Qwen3.8-Flash-Next geometry (`ModelGeometry` defaults).
    fn default() -> Self {
        Self {
            n_embd: 2560,
            n_layers: 48,
            qsa_interval: 4,
            ssm_state_size: 128,
            ssm_k_heads: 16,
            ssm_v_heads: 48,
            ssm_d_conv: 4,
            ssm_conv_channels: 10240,
            ssm_value_dim: 6144,
            n_head: 24,
            n_head_kv: 2,
            head_dim: 256,
            idx_q_heads: 4,
            idx_key_dim: 128,
            hc: 4,
            hc_lr: 320,
            n_expert: 512,
            n_ff: 640,
        }
    }
}

impl ModelGeometry {
    /// The runtime-compatibility key stored in every saved image.
    pub fn key(&self) -> [i64; 18] {
        [
            self.n_embd,
            self.n_layers,
            self.qsa_interval,
            self.ssm_state_size,
            self.ssm_k_heads,
            self.ssm_v_heads,
            self.ssm_d_conv,
            self.ssm_conv_channels,
            self.ssm_value_dim,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.idx_q_heads,
            self.idx_key_dim,
            self.hc,
            self.hc_lr,
            self.n_expert,
            self.n_ff,
        ]
    }

    /// Full-attention layer count; 0 for a non-positive interval (such a
    /// geometry is rejected by the sizing functions before this matters).
    pub fn n_qsa_layers(&self) -> i64 {
        if self.qsa_interval > 0 {
            self.n_layers / self.qsa_interval
        } else {
            0
        }
    }

    pub fn n_gdn_layers(&self) -> i64 {
        self.n_layers - self.n_qsa_layers()
    }
}

/// Which host-pinned pools of a streamed layer exist (`KvHostPools`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostPools {
    pub k_pool: bool,
    pub v_pool: bool,
    pub k_q: bool,
    pub v_q: bool,
    pub k_scale: bool,
    pub v_scale: bool,
    pub k_q4: bool,
    pub v_q4: bool,
}

impl HostPools {
    pub fn present(&self) -> bool {
        self.k_pool || self.k_q || self.k_q4 || self.v_q
    }
}

/// The residency map of a streamed layer (`KvStreamMap`): only the facts
/// validation checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamMap {
    pub n_blocks: i64,
    pub n_slots: i64,
    /// Every array (`page_table`, `slot_*`, `ctl`, `miss_*`) is allocated.
    pub complete: bool,
}

/// `QsaState` as the snapshot code sees it: format flags, extents and which
/// buffers exist.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QsaDesc {
    pub without_key: bool,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub kv_hybrid: bool,
    pub kv_rot: bool,
    pub k_pool: bool,
    pub v_pool: bool,
    pub k_q: bool,
    pub v_q: bool,
    pub k_scale: bool,
    pub v_scale: bool,
    pub k_q4: bool,
    pub v_q4: bool,
    pub page_table: bool,
    pub n_pages: i64,
    pub max_cells: i64,
    pub kv_mode: i32,
    pub n_slots: i64,
    pub host: HostPools,
    pub map: StreamMap,
    pub idx_pooled_rows: i64,
    pub idx_tail: bool,
    pub idx_dead: bool,
    pub idx_pooled: bool,
    pub idx_block_pos: bool,
}

impl QsaDesc {
    /// `qsa_kv_format`; `None` for a hybrid state, which must never reach a
    /// block mover (the original aborts the process there).
    pub fn kv_format(&self) -> Option<i32> {
        if self.kv_hybrid {
            return None;
        }
        Some(if self.without_key {
            KV_VALUE_INT8
        } else if self.kv_q4 {
            KV_Q4
        } else if self.kv_int8 {
            KV_INT8
        } else {
            KV_F16
        })
    }

    /// Which of `[K, V, K scale, V scale, pooled indexer]` exist, for the
    /// authoritative copy (`resident == false`, host pools when streamed) or
    /// the VRAM slots (`resident == true`).
    pub fn pools(&self, resident: bool) -> [bool; 5] {
        let host = self.kv_mode != 0 && !resident;
        let h = &self.host;
        if self.kv_hybrid {
            [self.k_q, self.v_q4, self.k_scale, false, self.idx_pooled]
        } else if self.kv_q4 {
            [
                if host { h.k_q4 } else { self.k_q4 },
                if host { h.v_q4 } else { self.v_q4 },
                false,
                false,
                self.idx_pooled,
            ]
        } else if self.kv_int8 {
            [
                if host { h.k_q } else { self.k_q },
                if host { h.v_q } else { self.v_q },
                if host { h.k_scale } else { self.k_scale },
                if host { h.v_scale } else { self.v_scale },
                self.idx_pooled,
            ]
        } else {
            [
                if host { h.k_pool } else { self.k_pool },
                if host { h.v_pool } else { self.v_pool },
                false,
                false,
                self.idx_pooled,
            ]
        }
    }
}

/// The session fields the snapshot code reads (`SessionState`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionShape {
    pub max_cells: i64,
    pub layer_lo: i64,
    pub layer_hi: i64,
    pub qsa_ord0: i64,
    pub qsa_alloc: i64,
    pub gdn_alloc: i64,
    pub has_gdn_state: bool,
    pub has_ple_hist: bool,
}

/// A session carve plus its QSA state descriptors, indexed by GLOBAL ordinal
/// (the array holds the owned rows at `qsa_ord0 .. qsa_ord0 + qsa_alloc`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionSpec {
    pub shape: SessionShape,
    pub qsa: Vec<QsaDesc>,
}

impl SessionSpec {
    /// `owned_qsa`: allocated QSA states (clamped at zero).
    pub fn owned_qsa(&self) -> usize {
        usize::try_from(self.shape.qsa_alloc.max(0)).unwrap_or(0)
    }

    /// `owned(ss, j)`: the j-th state this session owns; `None` if the array
    /// does not hold it (the original would read out of bounds).
    pub fn owned(&self, j: usize) -> Option<&QsaDesc> {
        let ord0 = usize::try_from(self.shape.qsa_ord0).ok()?;
        self.qsa.get(ord0.checked_add(j)?)
    }
}

/// A layer whose K/V the snapshot moves: an owned main layer or the draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvLayer {
    Main(usize),
    Draft,
}

/// The five payloads of a layer, in `ConversationKv` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvPool {
    K,
    V,
    KScale,
    VScale,
    Pooled,
}

impl KvPool {
    pub const ALL: [KvPool; 5] = [
        KvPool::K,
        KvPool::V,
        KvPool::KScale,
        KvPool::VScale,
        KvPool::Pooled,
    ];
}

/// Per-owned-layer indexer running state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IdxKind {
    Tail,
    Dead,
    BlockPos,
}

/// A device byte range the snapshot code reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRegion {
    /// `ss.gdn_state`: every owned GDN layer's recurrence and convolution.
    Gdn,
    /// `ss.ple_hist`: the PLE history window.
    PleHist,
    /// A running-state buffer of owned QSA layer `layer`.
    Idx { layer: usize, kind: IdxKind },
    /// A K/V payload; `resident` selects the VRAM slots over the
    /// authoritative copy (they differ only for streamed layers).
    Kv {
        layer: KvLayer,
        pool: KvPool,
        resident: bool,
    },
}

/// Conversation errors carry the original's message text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvError(pub String);

impl fmt::Display for ConvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ConvError {}

pub type ConvResult<T> = Result<T, ConvError>;

pub(crate) fn fail<T>(message: &str) -> ConvResult<T> {
    Err(ConvError(format!("conversation snapshot: {message}")))
}

/// The abstract device. Every method that can fail returns the backend's
/// message, which the snapshot code wraps with the original's prefix.
pub trait StateMemory {
    /// `cudaDeviceSynchronize`.
    fn synchronize(&mut self) -> Result<(), String>;
    /// Copy `dst.len()` bytes of `region` starting at `offset` into `dst`.
    fn read(&mut self, region: StateRegion, offset: usize, dst: &mut [u8]) -> Result<(), String>;
    /// Copy `src` into `region` starting at `offset`.
    fn write(&mut self, region: StateRegion, offset: usize, src: &[u8]) -> Result<(), String>;
    /// `ss.ple_prev`: the last two committed tokens, oldest first, -1 if none.
    fn set_ple_prev(&mut self, prev: [i32; 2]);
    /// `kv_stream_reset` of a streamed layer: every VRAM slot becomes cold, so
    /// the next resolve refills them from the restored authoritative pool.
    fn reset_streaming_residency(&mut self, layer: KvLayer) -> Result<(), String>;
    /// `kv_ring_restore`: copy host blocks `[begin, end)` into the ring slots
    /// (`block % n_slots`) of a drafter ring.
    fn restore_ring(
        &mut self,
        layer: KvLayer,
        format: i32,
        begin_block: i64,
        end_block: i64,
        n_slots: i64,
    ) -> Result<(), String>;
}
