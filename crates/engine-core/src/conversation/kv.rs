//! Per-layer K/V snapshot sizing, capture, validation and restore, port of
//! `core/conversation_snapshot.cpp` (`conversation_kv_*`).
//!
//! Payloads are the identity-layout pages and completed indexer rows of one
//! layer. For streamed layers the source is the authoritative host pool, never
//! the replaceable VRAM slots; a restore refills the slots lazily (mode 1) or
//! rewrites the drafter ring (mode 2).

use super::cache::ConversationKv;
use super::checked::{add, product};
use super::model::{
    ConvError, ConvResult, IDX_BLOCK, KV_HYBRID, KV_ROTATED, KvLayer, KvPool, ModelGeometry, PAGE_SIZE,
    Q4_0_BLOCK_BYTES, QsaDesc, RingBlocks, StateMemory, StateRegion, fail,
};

#[derive(Clone, Copy, Debug)]
struct Layout {
    format: i32,
    cells: i64,
    pooled_rows: i64,
    page_size: i64,
    data: usize,
    scales: usize,
    pooled: usize,
    value_data: usize,
    value_scales: usize,
}

/// Which layer of which session state a K/V image is saved from, restored into or verified against: the layer, its
/// QSA descriptor, the model geometry, the token count and whether the indexer rows travel too.
#[derive(Clone, Copy)]
pub struct KvTarget<'a> {
    pub layer: KvLayer,
    pub st: &'a QsaDesc,
    pub g: &'a ModelGeometry,
    pub upto: i64,
    pub has_index_rows: bool,
}

struct Verifier<'a> {
    mem: &'a mut dyn StateMemory,
    buffer: Vec<u8>,
    hash: u64,
    error: Option<ConvError>,
}

mod impl_layout;
#[allow(unused_imports)]
pub use impl_layout::kv_bytes;
#[allow(unused_imports)]
pub use impl_layout::kv_capture_bytes;
#[allow(unused_imports)]
use impl_layout::kv_q4_bytes_per_head;
#[allow(unused_imports)]
use impl_layout::layout;
#[allow(unused_imports)]
use impl_layout::region;
#[allow(unused_imports)]
use impl_layout::transfer_err;
#[allow(unused_imports)]
use impl_layout::valid;
#[allow(unused_imports)]
use impl_layout::valid_extent;
mod kv_image_save_restore;
#[allow(unused_imports)]
pub use kv_image_save_restore::kv_restore;
#[allow(unused_imports)]
pub use kv_image_save_restore::kv_save;
#[allow(unused_imports)]
pub use kv_image_save_restore::kv_validate;
mod kv_image_readback;
#[allow(unused_imports)]
pub use kv_image_readback::kv_verify;
