//! Fixed asset `qsa_cluster.cu`: the decode QSA top-k on a thread-block cluster (`leleka_qsa_topk_cluster`, Strata `block_topk_cluster_kernel`,
//! docs/upstream-port-plan.md row 2.5). sm_90+ only. Pure data: PTX bytes, entry name, pin.
use crate::kar_decode_levels::{KarDecodeError, PtxPin, admit_ptx};
use std::ffi::CStr;

pub(crate) const PTX: &[u8] = concat!(include_str!("qsa_cluster.ptx"), "\0").as_bytes();
pub(crate) const ENTRIES: &[&CStr] = &[c"leleka_qsa_topk_cluster"];
pub(crate) const TOPK_CLUSTER: usize = 0;
/// CTAs per query: the cluster size and the grid's x extent.
pub(crate) const CLUSTER_CTAS: u32 = 8;
/// Threads per CTA.
pub(crate) const BLOCK: u32 = 1024;
/// Dynamic shared memory of one CTA: the keys of ceil(max_blocks / 8) blocks.
pub(crate) fn dynamic_smem(max_blocks: usize) -> u32 {
    (max_blocks.div_ceil(CLUSTER_CTAS as usize) * 4) as u32
}
/// Frozen by `scripts/gpu-bringup/reseal_own.py` after `compile_assets.py` (extra-seal-plan.json, group qsa-cluster).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        147, 254, 188, 163, 187, 132, 34, 2, 87, 206, 153, 133, 97, 24, 148, 223, 219, 213, 206,
        202, 11, 223, 165, 148, 222, 70, 39, 17, 38, 243, 17, 103,
    ],
    ptx_sha256: [
        60, 132, 16, 98, 99, 168, 233, 124, 37, 148, 140, 163, 88, 27, 187, 220, 19, 80, 17, 95,
        215, 11, 103, 205, 137, 16, 98, 13, 232, 205, 25, 25,
    ],
};
pub(crate) fn admit() -> Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}
