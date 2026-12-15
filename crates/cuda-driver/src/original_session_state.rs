//! Source port of core/session.hpp and session.cpp session_bytes/init/release.
//! Carved spans are offsets in one retained ACTUAL whole arena, never device
//! allocations, initialized QSA products, current-row or session certificates.
//! Root must supply the actual QSA mapped-staging/table-builder/registry adapters.
#[allow(dead_code)]
mod conversation;
#[cfg(test)]
use crate::{Error, Result};
pub use conversation::{
    OriginalGeometryFacts, OriginalHostKv, OriginalIdxKind, OriginalKvLayer, OriginalKvPool, OriginalQsaFacts,
    OriginalRegion, OriginalSessionBytes, OriginalSessionControl, OriginalSessionFacts,
};

/// The host blocks `[begin, end)` of a drafter ring and the number of ring slots they land in (`block % slots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OriginalRingBlocks {
    pub begin: i64,
    pub end: i64,
    pub slots: i64,
}

#[cfg(test)]
const ALIGN: usize = 256;
#[cfg(test)]
const PLE_HIST: usize = 9;
#[cfg(test)]
const PLE_DIM: usize = 10240;

/// ModelGeometry values, supplied from the authentic loaded model by Root.
/// This type sizes memory and carries no model-source authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(crate) struct OriginalSessionGeometry {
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

/// Snapshot of Original startup globals. Main/ring OFF env decisions must be
/// resolved once by the actual operator adapter, never inferred during replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(crate) struct OriginalSessionKvPolicy {
    pub resident_cells: usize,
    pub main_off: bool,
    pub ring_off: bool,
    pub ring_cells: isize,
    pub without_key: bool,
    pub int8: bool,
    pub int8_rotate: bool,
    pub q4: bool,
    pub hybrid: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(crate) struct OriginalSessionSpan {
    pub offset: usize,
    pub bytes: usize,
}
#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct OriginalSessionQsaLayout {
    pub ordinal: usize,
    pub mode: u8,
    pub pages: usize,
    pub slots: usize,
    pub pooled_rows: usize,
    pub regions: Vec<(&'static str, OriginalSessionSpan)>,
    pub cos: OriginalSessionSpan,
    pub sin: OriginalSessionSpan,
    pub host_kv_bytes: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub kv_hybrid: bool,
    pub kv_rotate: bool,
}
#[cfg(test)]
struct Cursor {
    base: usize,
    used: usize,
}
#[cfg(test)]
struct QsaPrice {
    mode: u8,
    pages: usize,
    slots: usize,
    pooled_rows: usize,
    charge: usize,
}

/// The layer range `[lo, hi)` a session holds; `hi == -1` means up to the last layer.
#[derive(Clone, Copy)]
#[cfg(test)]
pub(crate) struct OriginalLayerBounds {
    pub lo: i64,
    pub hi: i64,
}

/// What a QSA state is carved against: the model geometry, the cell count and the KV policy.
#[derive(Clone, Copy)]
#[cfg(test)]
pub(crate) struct OriginalSessionShape {
    pub geometry: OriginalSessionGeometry,
    pub cells: usize,
    pub policy: OriginalSessionKvPolicy,
}

/// Two distinct Original counts: advertised session_bytes vs aligned init used.
/// Metadata describes actual byte layout; it does not certify initialized state.
#[cfg(test)]
pub(crate) struct OriginalSessionLayout {
    pub geometry: OriginalSessionGeometry,
    pub policy: OriginalSessionKvPolicy,
    pub max_cells: usize,
    pub layer_lo: usize,
    pub layer_hi: usize,
    pub qsa_ord0: usize,
    pub qsa_alloc: usize,
    pub gdn_alloc: usize,
    pub session_bytes: usize,
    pub gdn_state: OriginalSessionSpan,
    pub qsa: Vec<Option<OriginalSessionQsaLayout>>,
    pub ple_hist: OriginalSessionSpan,
}

#[cfg(test)]
mod add;
#[cfg(test)]
use add::add;
#[cfg(test)]
use add::align;
#[cfg(test)]
use add::mul;
#[cfg(test)]
use add::parts;
#[cfg(test)]
use add::product;
#[cfg(test)]
use add::sum;
#[cfg(test)]
use add::sum16;
#[cfg(test)]
mod qsa_price;
#[cfg(test)]
use qsa_price::qsa_carve;
#[cfg(test)]
use qsa_price::qsa_price;
#[cfg(test)]
pub(crate) use qsa_price::session_bytes;
#[cfg(test)]
mod original_session_layout;
