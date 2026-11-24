//! The geometry of the expert tier probe: the shape the probe's verifier bank is sized for.
use crate::original_verify::OriginalVerifyGeometry;

/// The probe geometry: the model's MoE shape with a small context and vocabulary (no head runs here).
pub fn expert_probe_geometry(max_t: usize, max_expert_blob: usize) -> OriginalVerifyGeometry {
    OriginalVerifyGeometry {
        max_t,
        n: 2560,
        hc: 4,
        lr: 320,
        ff: 640,
        experts: 512,
        k: 10,
        channels: 10240,
        value_heads: 48,
        key_heads: 16,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        index_heads: 4,
        index_dim: 128,
        index_block: 4,
        selection: 2051,
        max_cells: 256,
        vocabulary: 1024,
        max_expert_blob,
    }
}
