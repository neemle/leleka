//! Private fixed GR ABI. No executable or entry name comes from a caller.
use crate::{Error, Result, ffi};
use std::{
    ffi::{CStr, c_void},
    ptr::NonNull,
    sync::OnceLock,
};

#[cfg(test)]
#[path = "asset_validation_cache_tests.rs"]
mod asset_validation_cache_tests;
#[cfg(test)]
mod tests;

mod mtp_s2_full_layout;
mod operation;
pub(super) use mtp_s2_full_layout::mtp_dense_layout;
use mtp_s2_full_layout::mtp_extended_layout;
use mtp_s2_full_layout::mtp_input_layout;
pub(super) use mtp_s2_full_layout::mtp_s2_full_layout;
mod qsa_layout;
use qsa_layout::gdn_layout;
use qsa_layout::moe_layout;
use qsa_layout::ple_layout;
pub(super) use qsa_layout::qsa_layout;
mod asset_validation_and_bf16_layout;
pub(super) use asset_validation_and_bf16_layout::bf16_layout;
use asset_validation_and_bf16_layout::gdn_asset;
use asset_validation_and_bf16_layout::gr_asset;
use asset_validation_and_bf16_layout::inspect_ptx;
pub(super) use asset_validation_and_bf16_layout::kar_ple_layout;
use asset_validation_and_bf16_layout::moe_asset;
use asset_validation_and_bf16_layout::ple_asset;
use asset_validation_and_bf16_layout::qsa_asset;
mod asset;
pub(super) use asset::asset;
pub(crate) use asset::sha256;
mod mock_asset;
pub(super) use mock_asset::gr_batch_preview_ptx;
#[cfg(test)]
pub(super) use mock_asset::mock_asset;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub(crate) use mock_asset::q6_batch_preview_ptx;

mod n_types;
pub(super) use n_types::Asset;
pub(super) use n_types::H;
pub(super) use n_types::HC;
pub(super) use n_types::Layout;
pub(super) use n_types::N;
pub(super) use n_types::OPERATIONS;
pub(super) use n_types::Operation;
use n_types::PTX_PROOFS;
use n_types::PtxProof;
pub(super) use n_types::QSA_OPERATIONS;
use n_types::ROUTE_ASSET;
pub(super) use n_types::Receipt;
mod bf16_receipt_types;
use bf16_receipt_types::BF16_ASSETS;
use bf16_receipt_types::GDN_ASSETS;
use bf16_receipt_types::GDN_RECEIPT;
use bf16_receipt_types::GR_ASSETS;
use bf16_receipt_types::GR_RECEIPT;
use bf16_receipt_types::MOE_ASSETS;
use bf16_receipt_types::MOE_RECEIPT;
use bf16_receipt_types::PLE_ASSETS;
use bf16_receipt_types::PLE_RECEIPT;
use bf16_receipt_types::PLE_VALUE_FULL_ASSET;
use bf16_receipt_types::QSA_NATIVE_RECEIPT;
use bf16_receipt_types::QSA_SELECT_RECEIPT;
mod qsa_attention_receipt_types;
use qsa_attention_receipt_types::KAR_PLE_ASSETS;
#[cfg(test)]
use qsa_attention_receipt_types::KAR_PLE_RECEIPT;
use qsa_attention_receipt_types::MTP_DENSE_ASSETS;
use qsa_attention_receipt_types::MTP_GR_RECEIPT;
use qsa_attention_receipt_types::MTP_INPUT_ASSETS;
use qsa_attention_receipt_types::MTP_S2_RECEIPT;
use qsa_attention_receipt_types::QSA_ASSETS;
use qsa_attention_receipt_types::QSA_ATTENTION_RECEIPT;
use qsa_attention_receipt_types::QSA_GATE_RECEIPT;
mod mtp_extended_assets_types;
pub(super) use mtp_extended_assets_types::Arguments;
use mtp_extended_assets_types::MTP_EXTENDED_ASSETS;
use mtp_extended_assets_types::MTP_S2_FULL_ASSETS;
use mtp_extended_assets_types::Storage;
