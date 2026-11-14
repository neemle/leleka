use super::CStr;

#[path = "mtp_original_full_symbols/assets_types.rs"]
mod assets_types;
#[allow(unused_imports)]
pub(super) use assets_types::ASSETS;
#[path = "mtp_original_full_symbols/chain_asset_types.rs"]
mod chain_asset_types;
#[allow(unused_imports)]
pub(super) use chain_asset_types::CHAIN_ASSET;
#[allow(unused_imports)]
pub(super) use chain_asset_types::CHAIN_QSA_CHUNK;
#[allow(unused_imports)]
pub(super) use chain_asset_types::CHAIN_QSA_MERGE_N;
#[allow(unused_imports)]
pub(super) use chain_asset_types::CHAIN_ROW_TOP_PROB;
#[allow(unused_imports)]
pub(super) use chain_asset_types::CHAIN_SAMPLER_GREEDY;
#[allow(unused_imports)]
pub(super) use chain_asset_types::DAILY_ASSET;
#[allow(unused_imports)]
pub(super) use chain_asset_types::DAILY_CHUNK;
#[allow(unused_imports)]
pub(super) use chain_asset_types::DAILY_MERGE_V2;

/// The sealed batched numerical guard (`LELEKA_DRAFT_CHECK_MERGE`); loaded only when the switch is on, so it is not a
/// slot of `ASSETS` and moves no index.
#[allow(unused_imports)]
pub(super) static CHECK_BATCH: (&[u8], &[&std::ffi::CStr]) =
    (include_bytes!("mtp_original_check_batch.ptx"), &[c"mtp_original_check_batch"]);

/// Length (with the terminal NUL) and sha256 of the body of `mtp_original_check_batch.ptx`, compiled from
/// `mtp_original_check_batch.cu` by `scripts/gpu-bringup/compile_assets.py` (nvcc 13.2.86, the plan entry of
/// `extra-seal-plan.json`) and installed by `seal_pins.py`.
pub(super) const CHECK_BATCH_PIN: (usize, [u8; 32]) = (
    2050,
    [
        0x89, 0x7d, 0xf5, 0x42, 0x89, 0x1f, 0x07, 0x6f, 0xdc, 0x3e, 0x9c, 0x12, 0x80, 0xfb, 0xd0, 0x94, 0x82, 0x5a,
        0x19, 0x79, 0xfc, 0x74, 0xac, 0x15, 0x12, 0x4f, 0xce, 0x82, 0x34, 0x70, 0x6a, 0x66,
    ],
);
