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
/// `LELEKA_PREFILL_FAST_DEQUANT=0`: the original one-thread-per-32-values GDN weight dequantization (A/B arm).
pub(crate) fn fast_dequant() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch("LELEKA_PREFILL_FAST_DEQUANT", &ON)
}
/// Frozen by `scripts/gpu-bringup/seal_pins.py` after `compile_assets.py` (extra-seal-plan.json, group prefill-stage).
pub(crate) const PIN: PtxPin = PtxPin {
    source_sha256: [
        62, 152, 220, 4, 61, 27, 47, 181, 125, 201, 35, 79, 65, 232, 25, 204, 213, 251, 26, 196,
        227, 189, 129, 148, 111, 236, 159, 49, 220, 12, 209, 126,
    ],
    ptx_sha256: [
        58, 172, 190, 244, 95, 237, 102, 24, 35, 249, 80, 10, 86, 139, 13, 137, 100, 239, 106, 32,
        102, 100, 186, 106, 66, 211, 116, 179, 226, 187, 1, 6,
    ],
};
pub(crate) fn admit() -> Result<(), KarDecodeError> {
    admit_ptx(PTX, &PIN)
}
