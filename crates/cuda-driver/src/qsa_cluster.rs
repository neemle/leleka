//! Fixed asset `qsa_cluster.cu`: the decode QSA top-k on a thread-block cluster (`leleka_qsa_topk_cluster`, Strata
//! `block_topk_cluster_kernel`). sm_90+ only. Pure data: PTX bytes, entry name,
//! pin.
use crate::kar_decode_levels::PtxPin;
#[cfg(test)]
use crate::kar_decode_levels::{KarDecodeError, admit_ptx};
#[cfg(test)]
use std::ffi::CStr;

pub(crate) const PTX: &[u8] = concat!(include_str!("qsa_cluster.ptx"), "\0").as_bytes();
#[cfg(test)]
pub(crate) const ENTRIES: &[&CStr] = &[c"leleka_qsa_topk_cluster"];
#[cfg(test)]
pub(crate) const TOPK_CLUSTER: usize = 0;
/// CTAs per query: the cluster size and the grid's x extent.
pub(crate) const CLUSTER_CTAS: u32 = 8;
/// Threads per CTA.
pub(crate) const BLOCK: u32 = 1024;
/// Dynamic shared memory of one CTA: the keys of ceil(max_blocks / 8) blocks.
pub(crate) fn dynamic_smem(max_blocks: usize) -> u32 {
    (max_blocks.div_ceil(CLUSTER_CTAS as usize) * 4) as u32
}
/// Per-arm override of the cluster top-k for paired A/B passes in one process (-1: none, 0: off, 1: on).
static OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_override(value: i8) {
    OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
/// The decode window records the cluster top-k: `LELEKA_QSA_CLUSTER=1` / `0`, the per-arm override first, else
/// `default_on`. Read when a stack records its windows. (The driver turns it off again on a card below sm_90.)
pub fn requested(default_on: bool) -> bool {
    match OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => crate::settings::var("LELEKA_QSA_CLUSTER").map_or(default_on, |v| v == "1"),
    }
}
/// Frozen by `scripts/gpu-bringup/reseal_own.py` after `compile_assets.py` (extra-seal-plan.json, group qsa-cluster).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        147, 254, 188, 163, 187, 132, 34, 2, 87, 206, 153, 133, 97, 24, 148, 223, 219, 213, 206, 202, 11, 223, 165,
        148, 222, 70, 39, 17, 38, 243, 17, 103,
    ],
    ptx_sha256: [
        60, 132, 16, 98, 99, 168, 233, 124, 37, 148, 140, 163, 88, 27, 187, 220, 19, 80, 17, 95, 215, 11, 103, 205,
        137, 16, 98, 13, 232, 205, 25, 25,
    ],
};
#[cfg(test)]
pub(crate) fn admit() -> Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_asset_is_the_sealed_one_and_the_dynamic_shared_memory_holds_one_eighth_of_the_keys() {
        assert!(
            super::admit().is_ok(),
            "qsa_cluster.ptx does not match its pin (reseal with scripts/gpu-bringup/reseal_own.py)"
        );
        let text = std::str::from_utf8(&super::PTX[..super::PTX.len() - 1]).expect("PTX is text");
        assert!(text.contains(".visible .entry leleka_qsa_topk_cluster("));
        assert!(
            text.contains("barrier.cluster.arrive") && text.contains("mapa.u64"),
            "the kernel must use cluster barriers and distributed shared memory"
        );
        // 65,538 blocks of a 262,144-cell context: 8,193 keys of 4 bytes per CTA
        assert_eq!(super::dynamic_smem(65_538), 8_193 * 4);
        assert_eq!(super::dynamic_smem(8), 4);
        assert_eq!(super::dynamic_smem(9), 8);
    }
}
