//! Source port of core/session.hpp and session.cpp session_bytes/init/release.
//! Carved spans are offsets in one retained ACTUAL whole arena, never device
//! allocations, initialized QSA products, current-row or session certificates.
//! Root must supply the actual QSA mapped-staging/table-builder/registry adapters.
#[path = "original_session_rope.rs"]
mod rope;
pub(crate) use rope::{OriginalRopeScaling, OriginalRopeScalingType, OriginalRopeTable, OriginalRopeUpload};
#[allow(dead_code)]
#[path = "original_conversation_state.rs"]
mod conversation;
#[path = "original_session_qsa_init.rs"]
mod qsa_init;
use crate::{Context, DeviceBuffer, Error, Result, combine};
#[allow(unused_imports)]
pub(crate) use conversation::OriginalConversationAccess;
#[allow(unused_imports)]
pub use conversation::{
    OriginalGeometryFacts, OriginalHostKv, OriginalIdxKind, OriginalKvLayer, OriginalKvPool, OriginalQsaFacts,
    OriginalRegion, OriginalSessionBytes, OriginalSessionControl, OriginalSessionFacts,
};
use std::rc::Rc;

/// The host blocks `[begin, end)` of a drafter ring and the number of ring slots they land in (`block % slots`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OriginalRingBlocks {
    pub begin: i64,
    pub end: i64,
    pub slots: i64,
}

const ALIGN: usize = 256;
const PLE_HIST: usize = 9;
const PLE_DIM: usize = 10240;

/// ModelGeometry values, supplied from the authentic loaded model by Root.
/// This type sizes memory and carries no model-source authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
pub(crate) struct OriginalSessionSpan {
    pub offset: usize,
    pub bytes: usize,
}
#[derive(Clone, Debug)]
pub(crate) struct OriginalSessionQsaLayout {
    pub ordinal: usize,
    pub arena: OriginalSessionSpan,
    pub mode: u8,
    pub pages: usize,
    pub slots: usize,
    pub pooled_rows: usize,
    pub regions: Vec<(&'static str, OriginalSessionSpan)>,
    pub cos: OriginalSessionSpan,
    pub sin: OriginalSessionSpan,
    pub host_step_bytes: usize,
    pub host_position_bytes: usize,
    pub host_kv_bytes: usize,
    pub kv_int8: bool,
    pub kv_q4: bool,
    pub kv_hybrid: bool,
    pub kv_rotate: bool,
    owns_rope: bool,
}
struct Cursor {
    base: usize,
    used: usize,
}
struct QsaPrice {
    mode: u8,
    pages: usize,
    slots: usize,
    pooled_rows: usize,
    charge: usize,
}

/// The layer range `[lo, hi)` a session holds; `hi == -1` means up to the last layer.
#[derive(Clone, Copy)]
pub(crate) struct OriginalLayerBounds {
    pub lo: i64,
    pub hi: i64,
}

/// What a QSA state is carved against: the model geometry, the cell count and the KV policy.
#[derive(Clone, Copy)]
pub(crate) struct OriginalSessionShape {
    pub geometry: OriginalSessionGeometry,
    pub cells: usize,
    pub policy: OriginalSessionKvPolicy,
}

/// Two distinct Original counts: advertised session_bytes vs aligned init used.
/// Metadata describes actual byte layout; it does not certify initialized state.
pub(crate) struct OriginalSessionLayout {
    pub geometry: OriginalSessionGeometry,
    pub policy: OriginalSessionKvPolicy,
    pub max_cells: usize,
    pub k: usize,
    pub layer_lo: usize,
    pub layer_hi: usize,
    pub qsa_ord0: usize,
    pub qsa_alloc: usize,
    pub gdn_ord0: usize,
    pub gdn_alloc: usize,
    pub session_bytes: usize,
    pub init_used: usize,
    pub gdn: [OriginalSessionSpan; 16],
    pub gdn_state: OriginalSessionSpan,
    pub qsa_state_arena: OriginalSessionSpan,
    pub qsa: Vec<Option<OriginalSessionQsaLayout>>,
    pub qsa_buffers: [OriginalSessionSpan; 18],
    pub moe: [OriginalSessionSpan; 9],
    pub block: [OriginalSessionSpan; 8],
    pub gr: [OriginalSessionSpan; 5],
    pub ple_hist: OriginalSessionSpan,
}

/// Owns the arena and host pointer-array metadata. It deliberately has no
/// initialized()/ready() API: qsa_state_init dependencies are not supplied here.
pub(crate) struct OriginalSessionState<'ctx> {
    context: &'ctx Context<'ctx>,
    arena: Option<Rc<DeviceBuffer<'ctx>>>,
    layout: OriginalSessionLayout,
    pub ple_prev: [i32; 2],
    pub ple_token: i32,
    released: bool,
    registry_uncertain: bool,
}

mod add_fn;
#[allow(unused_imports)]
use add_fn::add;
#[allow(unused_imports)]
use add_fn::align;
#[allow(unused_imports)]
use add_fn::mul;
#[allow(unused_imports)]
use add_fn::parts;
#[allow(unused_imports)]
use add_fn::product;
#[allow(unused_imports)]
use add_fn::q8k;
#[allow(unused_imports)]
use add_fn::sum;
#[allow(unused_imports)]
use add_fn::sum16;
mod qsa_price_fn;
#[allow(unused_imports)]
use qsa_price_fn::qsa_carve;
#[allow(unused_imports)]
use qsa_price_fn::qsa_price;
#[allow(unused_imports)]
pub(crate) use qsa_price_fn::session_bytes;
mod impl_originalsessionlayout;
