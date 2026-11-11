//! The closed MTP loader profile (`leleka-cuda-model`) against the owners it restates; those owners live in this crate,
//! so the check moved here with the S24 split (STRA-338).
use leleka_cuda_model::original_mtp_loader::{
    CLOSED_WINDOW, EXPERT_BLOB_BYTES, PROFILE_HEAD_DIM, PROFILE_HEADS, PROFILE_INDEX_DIM, PROFILE_KV_HEADS,
    PROFILE_N_EXPERT,
};

/// The pure constants restate the closed owners. This compile-checked test (runs on Linux/CI, not on the macOS
/// harness) pins them to the session geometry and ring window the retained code actually uses.
#[test]
fn closed_profile_constants_match_the_retained_owners() {
    let g = crate::original_session_state::OriginalSessionGeometry::original();
    assert_eq!(g.experts as u64, PROFILE_N_EXPERT);
    assert_eq!(g.heads as u64, PROFILE_HEADS);
    assert_eq!(g.kv_heads as u64, PROFILE_KV_HEADS);
    assert_eq!(g.head_dim as u64, PROFILE_HEAD_DIM);
    assert_eq!(g.index_dim as u64, PROFILE_INDEX_DIM);
    assert_eq!(crate::MTP_ORIGINAL_WINDOW as i64, CLOSED_WINDOW);
    assert_eq!(EXPERT_BLOB_BYTES, 3 * (2560 * 640 * 18 / 64));
}
