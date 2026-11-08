//! `conversation_snapshot_test.cpp` and `conversation_validation_test.cpp`
//! ported check for check. The CUDA test runs the real device; here the same
//! control flow runs against [`HostMemory`], including the validation test's
//! fault injection (failed first/later copy, failed pre/post synchronize).

use super::cache::{
    ConversationCheckpoint, ConversationImageKey, ConversationKv, ConversationKvReuse, SavedConversation,
};
use super::kv::{KvTarget, kv_bytes, kv_restore, kv_save, kv_verify};
use super::model::{
    IDX_BLOCK, IdxKind, KV_F16, KV_INT8, KV_Q4, KV_VALUE_INT8, KvLayer, KvPool, ModelGeometry, QsaDesc, SessionShape,
    SessionSpec, StateRegion, StreamMap,
};
use super::snapshot::{
    ConversationView, RestoreOutcome, SnapshotSession, snapshot_bytes, snapshot_capture_bytes, snapshot_restore,
    snapshot_save, snapshot_validate,
};
use super::state::{checkpoint_restore, checkpoint_save, checkpoint_validate, session_sizes, state_sizes};
use super::testing::HostMemory;

pub(super) const HYBRID: i32 = 3;

/// The model geometry of a fixture and the number of four-cell pages of its layer (`max_cells = 4 * n_pages`).
#[derive(Clone, Copy)]
pub(super) struct FixtureGeometry {
    pub(super) g: ModelGeometry,
    pub(super) n_pages: i64,
}

/// The C++ `Fixture`: one layer's pools (device slots plus host pools for a
/// streamed layer) registered in a [`HostMemory`].
pub(super) struct Fixture {
    pub(super) g: ModelGeometry,
    pub(super) st: QsaDesc,
    pub(super) layer: KvLayer,
    pub(super) sizes: [usize; 5],
}

/// What one `full_session` run observed, for the golden comparison.
struct Observation {
    estimate: usize,
    a: SavedConversation,
    b: SavedConversation,
    restored: SavedConversation,
    ple_prev: [i32; 2],
}

// ---------------------------------------------------------------------------------------------------------------
// conversation_validation_test.cpp

struct Pools {
    st: QsaDesc,
    data: Vec<Vec<u8>>,
}

#[path = "snapshot_tests/layer_snapshots_are_byte_exact.rs"]
mod layer_snapshots_are_byte_exact;

mod kv_region_fn;
#[allow(unused_imports)]
use kv_region_fn::equal;
#[allow(unused_imports)]
pub(super) use kv_region_fn::kv_region;
#[allow(unused_imports)]
use kv_region_fn::mk_view;
#[allow(unused_imports)]
use kv_region_fn::q4_per_head;
mod kv_level_fn;
#[allow(unused_imports)]
use kv_level_fn::kv_level;
mod full_session_fn;
#[allow(unused_imports)]
use full_session_fn::full_session;
mod fixture_fn;
mod impl_pools;
#[allow(unused_imports)]
use fixture_fn::fixture;
mod golden_state_fn;
#[allow(unused_imports)]
use golden_state_fn::assert_checkpoint;
#[allow(unused_imports)]
use golden_state_fn::assert_image;
#[allow(unused_imports)]
use golden_state_fn::assert_kv;
#[allow(unused_imports)]
use golden_state_fn::fnv;
#[allow(unused_imports)]
use golden_state_fn::fnv_buf;
#[allow(unused_imports)]
use golden_state_fn::golden_state;
