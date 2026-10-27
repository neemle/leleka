//! Fixed asset of the batched prefill input stage (`prefill_stage.cu`): chunk-wide KAR PLE scatter/decode and the
//! embedding broadcast of `OriginalPromptDevice::initialize_staged`. Pure data: the PTX bytes, the entry names and
//! the pin that `admit` checks before the module is ever handed to the driver.
use crate::kar_decode_levels::{KarDecodeError, PtxPin, admit_ptx};
use std::ffi::CStr;

/// The PTX plus the single ABI NUL, like every other fixed asset.
pub(crate) static PTX: &[u8] = concat!(include_str!("prefill_stage.ptx"), "\0").as_bytes();
/// Module entry order: the index passed to `KernelModule::launch`.
pub(crate) const ENTRIES: &[&CStr] = &[
    c"leleka_prefill_ple_scatter",
    c"leleka_prefill_ple_decode",
    c"leleka_prefill_embed_broadcast",
    c"leleka_prefill_gr_norm_rs",
    c"leleka_prefill_gr_mix_r",
    c"leleka_prefill_gr_write_norm_rs",
    c"leleka_prefill_gr_write",
    c"leleka_prefill_dequant_q8_0",
    c"leleka_prefill_dequant_q4_k",
    c"leleka_prefill_dequant_q5_k",
    c"leleka_prefill_dequant_q6_k",
    c"leleka_prefill_dequant_iq4_nl",
    c"leleka_prefill_dequant_iq4_xs",
    c"leleka_prefill_gdn_conv_tiled",
    c"leleka_prefill_gdn_l2",
    c"leleka_prefill_gdn_out_norm",
    c"leleka_prefill_gdn_rec",
    c"leleka_prefill_gdn_rec_kh",
];
/// Entry indices (positions in `ENTRIES`).
pub(crate) const GR_NORM_RS: usize = 3;
pub(crate) const GR_MIX_R: usize = 4;
pub(crate) const GR_WRITE_NORM_RS: usize = 5;
pub(crate) const GR_WRITE: usize = 6;
pub(crate) const DEQUANT_FIRST: usize = 7;
pub(crate) const GDN_CONV_TILED: usize = 13;
pub(crate) const GDN_L2: usize = 14;
pub(crate) const GDN_OUT_NORM: usize = 15;
pub(crate) const GDN_REC: usize = 16;
pub(crate) const GDN_REC_KH: usize = 17;

fn switch(name: &'static str, cell: &'static std::sync::OnceLock<bool>) -> bool {
    *cell.get_or_init(|| std::env::var(name).map_or(true, |v| v != "0"))
}
/// `LELEKA_PREFILL_FUSED_SCANS=0`: the separate finite-guard kernels of the GR read/inject and the GDN chain (A/B arm).
pub(crate) fn fused_scans() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch("LELEKA_PREFILL_FUSED_SCANS", &ON)
}
/// `LELEKA_PREFILL_FAST_REC=1` (EXPERIMENTAL, off by default): the two-barrier recurrence kernel. Bit-identical to the
/// original on the 3080 probe but not faster there, so it is not the default until a 5090 A/B shows a gain.
pub(crate) fn fast_rec() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_FAST_REC").is_ok_and(|v| v == "1"))
}
/// `LELEKA_PREFILL_GDN_KH`: the recurrence with one thread for the three value heads of a key head (Strata `gdn_rec_kh_kernel`, upstream
/// 4e69f974; docs/upstream-port-plan.md row 2.4). Bit-identical to the Original's recurrence (`gdn_recurrence_kh_equals_...` probe). `1` on,
/// `0` off; unset: see `GDN_KH_DEFAULT`. It needs all 64 of its blocks resident at once, so it is used only on a native sm_120 device.
pub(crate) fn gdn_kh_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LELEKA_PREFILL_GDN_KH").ok().as_deref() {
        Some("1") => true,
        Some(_) => false,
        None => GDN_KH_DEFAULT,
    })
}
/// Default of `LELEKA_PREFILL_GDN_KH` (flipped only after its gates, see the plan).
pub(crate) const GDN_KH_DEFAULT: bool = false;
/// The kh recurrence is wanted AND the current device is a native sm_120 card. Needs the context (enters it).
pub(crate) fn gdn_kh_usable(context: &crate::Context<'_>) -> bool {
    static USABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USABLE.get_or_init(|| {
        if !gdn_kh_requested() || admit().is_err() {
            return false;
        }
        #[cfg(feature = "sm86")]
        {
            let Ok(guard) = context.enter() else { return false };
            let native = crate::arch_ptx::native_sm120();
            guard.finish().is_ok() && native
        }
        #[cfg(not(feature = "sm86"))]
        {
            let _ = context;
            true
        }
    })
}
/// `LELEKA_PREFILL_FAST_DEQUANT=0`: the original one-thread-per-32-values GDN weight dequantization (A/B arm).
pub(crate) fn fast_dequant() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch("LELEKA_PREFILL_FAST_DEQUANT", &ON)
}
/// Frozen by `scripts/gpu-bringup/seal_pins.py` after `compile_assets.py` (extra-seal-plan.json, group prefill-stage).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        80, 81, 232, 240, 52, 248, 33, 39, 164, 170, 27, 163, 129, 232, 248, 242, 96, 15, 8, 146,
        54, 32, 25, 204, 181, 105, 187, 5, 212, 59, 122, 160,
    ],
    ptx_sha256: [
        37, 25, 204, 188, 19, 27, 174, 74, 164, 104, 242, 159, 204, 31, 184, 24, 32, 108, 102, 36,
        145, 196, 205, 85, 59, 234, 70, 171, 45, 248, 78, 55,
    ],
};
pub(crate) fn admit() -> Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}
