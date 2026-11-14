//! Fixed asset `qsa_late.cu`: the prompt QSA selection kernels that replace the position-dependent launches of the
//! indexer (`qsa_topk_ref`, `qsa_score_scan`) with identical results. Pure data: PTX bytes, entry names, pin, switch.
use crate::kar_decode_levels::{KarDecodeError, PtxPin, admit_ptx};
use std::ffi::CStr;

pub(crate) static PTX: &[u8] = concat!(include_str!("qsa_late.ptx"), "\0").as_bytes();
pub(crate) const ENTRIES: &[&CStr] = &[
    c"leleka_qsa_topk_fast",
    c"leleka_qsa_score_scan_fast",
    c"leleka_qsa_topk_wide",
    c"leleka_qsa_topk_wide_failed",
    c"leleka_qsa_topk_sample",
];
pub(crate) const TOPK_FAST: usize = 0;
pub(crate) const SCORE_SCAN_FAST: usize = 1;
pub(crate) const TOPK_WIDE: usize = 2;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const TOPK_WIDE_FAILED: usize = 3;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const TOPK_SAMPLE: usize = 4;
/// Frozen by `scripts/gpu-bringup/seal_pins.py` after `compile_assets.py` (extra-seal-plan.json, group qsa-late).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        64, 47, 113, 181, 108, 16, 68, 196, 128, 106, 244, 32, 149, 48, 241, 195, 61, 244, 215, 40, 122, 196, 211, 179,
        159, 198, 67, 87, 158, 195, 212, 27,
    ],
    ptx_sha256: [
        235, 200, 188, 10, 172, 27, 212, 167, 69, 64, 237, 36, 108, 0, 150, 13, 16, 21, 150, 48, 32, 17, 51, 230, 210,
        31, 48, 110, 254, 177, 186, 47,
    ],
};
pub(crate) fn admit() -> Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}
/// Per-pass override of the switch for paired A/B passes inside one process (-1: none, 0: original launches, 1: fast).
static OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_override(value: i8) {
    OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
/// `LELEKA_QSA_LATE=0` keeps the original selection launches (the A/B arm).
pub(crate) fn enabled() -> bool {
    match OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::settings::var("LELEKA_QSA_LATE").map_or(true, |v| v != "0"))
}
/// Row 2.5: which top-k kernel a prompt tile of `tile_reach` indexer blocks takes. `LELEKA_QSA_TOPK=fast` keeps
/// `leleka_qsa_topk_fast` (256 threads); `wide` takes the 1,024-thread kernel from `TOPK_WIDE_MIN_BLOCKS` on (Strata
/// `block_topk_wide_kernel`: -45 % per launch at 180k tokens and -49 % at 245k on the 5090, equal below ~32k,
/// docs/upstream-port-plan.md); unset: `TOPK_DEFAULT_WIDE`. Same ids either way.
pub(crate) const TOPK_WIDE_MIN_BLOCKS: usize = 10_000;
/// Per-arm override of `LELEKA_QSA_TOPK` (-1: none, 0: fast, 1: wide).
static TOPK_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_topk_override(value: i8) {
    TOPK_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
/// Default of `LELEKA_QSA_TOPK` (flipped after its R gate).
pub(crate) const TOPK_DEFAULT_WIDE: bool = true;
pub(crate) fn topk_entry(tile_reach: usize) -> (usize, u32) {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let wide = match TOPK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => *WIDE.get_or_init(|| match crate::settings::var("LELEKA_QSA_TOPK").ok().as_deref() {
            Some("wide") => true,
            Some(_) => false,
            None => TOPK_DEFAULT_WIDE,
        }),
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!(
            "leleka-serve qsa prompt top-k: {} (tiles of {} blocks and more), override {}",
            if wide { "wide" } else { "fast" },
            TOPK_WIDE_MIN_BLOCKS,
            TOPK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
        )
    });
    topk_choice(wide, tile_reach)
}
fn topk_choice(wide: bool, tile_reach: usize) -> (usize, u32) {
    if wide && tile_reach >= TOPK_WIDE_MIN_BLOCKS { (TOPK_WIDE, 1024) } else { (TOPK_FAST, 256) }
}
/// The switch is on, the asset is the sealed one and the device can load it: the sealed image is sm_120; a build with
/// `sm86` on a pre-Blackwell card loads the retargeted companion (docs/sm86-assets.md) only with
/// `LELEKA_QSA_LATE_SM86=1` (its identity gate has not run on sm_86 hardware: the cuBLAS-dependent probe
/// `qsa_late::gpu_tests` needs the pinned cuBLAS next to the card) and otherwise keeps the original launches.
pub(crate) fn usable(context: &crate::Context<'_>) -> bool {
    if !enabled() || admit().is_err() {
        return false;
    }
    #[cfg(feature = "sm86")]
    {
        let Ok(guard) = context.enter() else { return false };
        let loadable = crate::arch_ptx::loadable(PTX)
            && (crate::arch_ptx::native_sm120()
                || crate::settings::var("LELEKA_QSA_LATE_SM86").is_ok_and(|v| v == "1"));
        return guard.finish().is_ok() && loadable;
    }
    #[cfg(not(feature = "sm86"))]
    {
        let _ = context;
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_wide_topk_takes_only_the_long_tiles_and_only_when_asked() {
        assert_eq!(super::topk_choice(false, 60_000), (super::TOPK_FAST, 256));
        assert_eq!(super::topk_choice(true, super::TOPK_WIDE_MIN_BLOCKS - 1), (super::TOPK_FAST, 256));
        assert_eq!(super::topk_choice(true, super::TOPK_WIDE_MIN_BLOCKS), (super::TOPK_WIDE, 1024));
        assert_eq!(super::topk_choice(true, 65_538), (super::TOPK_WIDE, 1024));
        // the entry indices are the positions in ENTRIES
        for (i, name) in [
            (super::TOPK_FAST, "leleka_qsa_topk_fast"),
            (super::SCORE_SCAN_FAST, "leleka_qsa_score_scan_fast"),
            (super::TOPK_WIDE, "leleka_qsa_topk_wide"),
            (super::TOPK_WIDE_FAILED, "leleka_qsa_topk_wide_failed"),
            (super::TOPK_SAMPLE, "leleka_qsa_topk_sample"),
        ] {
            assert_eq!(super::ENTRIES[i].to_str().unwrap(), name);
        }
    }

    #[test]
    fn the_asset_is_the_sealed_one_and_exports_its_entries() {
        assert!(
            super::admit().is_ok(),
            "qsa_late.ptx does not match its pin (re-seal with scripts/gpu-bringup/seal_pins.py)"
        );
        let text = std::str::from_utf8(&super::PTX[..super::PTX.len() - 1]).expect("PTX is text");
        for entry in super::ENTRIES {
            assert!(text.contains(entry.to_str().unwrap()), "entry {entry:?} missing");
        }
    }
}

#[cfg(test)]
#[path = "qsa_late_gpu.rs"]
mod gpu_tests;
