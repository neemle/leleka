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

mod impl_operation;
mod mtp_s2_full_layout_fn;
#[allow(unused_imports)]
pub(super) use mtp_s2_full_layout_fn::mtp_dense_layout;
#[allow(unused_imports)]
use mtp_s2_full_layout_fn::mtp_extended_layout;
#[allow(unused_imports)]
use mtp_s2_full_layout_fn::mtp_input_layout;
#[allow(unused_imports)]
pub(super) use mtp_s2_full_layout_fn::mtp_s2_full_layout;
mod qsa_layout_fn;
#[allow(unused_imports)]
use qsa_layout_fn::gdn_layout;
#[allow(unused_imports)]
use qsa_layout_fn::moe_layout;
#[allow(unused_imports)]
use qsa_layout_fn::ple_layout;
#[allow(unused_imports)]
pub(super) use qsa_layout_fn::qsa_layout;
mod impl_operation_2;
#[allow(unused_imports)]
pub(super) use impl_operation_2::bf16_layout;
#[allow(unused_imports)]
use impl_operation_2::gdn_asset;
#[allow(unused_imports)]
use impl_operation_2::gr_asset;
#[allow(unused_imports)]
use impl_operation_2::inspect_ptx;
#[allow(unused_imports)]
pub(super) use impl_operation_2::kar_ple_layout;
#[allow(unused_imports)]
use impl_operation_2::moe_asset;
#[allow(unused_imports)]
use impl_operation_2::ple_asset;
#[allow(unused_imports)]
use impl_operation_2::qsa_asset;
mod asset_fn;
#[allow(unused_imports)]
pub(super) use asset_fn::asset;
#[allow(unused_imports)]
pub(crate) use asset_fn::sha256;
mod mock_asset_fn;
#[allow(unused_imports)]
pub(super) use mock_asset_fn::gr_batch_preview_ptx;
#[cfg(test)]
#[allow(unused_imports)]
pub(super) use mock_asset_fn::mock_asset;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
#[allow(unused_imports)]
pub(crate) use mock_asset_fn::q6_batch_preview_ptx;

mod n_types;
#[allow(unused_imports)]
pub(super) use n_types::Asset;
#[allow(unused_imports)]
pub(super) use n_types::H;
#[allow(unused_imports)]
pub(super) use n_types::HC;
#[allow(unused_imports)]
pub(super) use n_types::Layout;
#[allow(unused_imports)]
pub(super) use n_types::N;
#[allow(unused_imports)]
pub(super) use n_types::OPERATIONS;
#[allow(unused_imports)]
pub(super) use n_types::Operation;
#[allow(unused_imports)]
use n_types::PTX_PROOFS;
#[allow(unused_imports)]
use n_types::PtxProof;
#[allow(unused_imports)]
pub(super) use n_types::QSA_OPERATIONS;
#[allow(unused_imports)]
use n_types::ROUTE_ASSET;
#[allow(unused_imports)]
use n_types::ROUTE_RECEIPT;
#[allow(unused_imports)]
pub(super) use n_types::Receipt;
mod bf16_receipt_types;
#[allow(unused_imports)]
use bf16_receipt_types::BF16_ASSETS;
#[allow(unused_imports)]
use bf16_receipt_types::BF16_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::GDN_ASSETS;
#[allow(unused_imports)]
use bf16_receipt_types::GDN_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::GR_ASSETS;
#[allow(unused_imports)]
use bf16_receipt_types::GR_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::MOE_ASSETS;
#[allow(unused_imports)]
use bf16_receipt_types::MOE_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::PLE_ASSETS;
#[allow(unused_imports)]
use bf16_receipt_types::PLE_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::PLE_VALUE_FULL_ASSET;
#[allow(unused_imports)]
use bf16_receipt_types::PLE_VALUE_FULL_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::QSA_NATIVE_RECEIPT;
#[allow(unused_imports)]
use bf16_receipt_types::QSA_SELECT_RECEIPT;
mod qsa_attention_receipt_types;
#[allow(unused_imports)]
use qsa_attention_receipt_types::KAR_PLE_ASSETS;
#[allow(unused_imports)]
use qsa_attention_receipt_types::KAR_PLE_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_DENSE_ASSETS;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_DENSE_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_GR_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_INPUT_ASSETS;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_INPUT_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::MTP_S2_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::QSA_ASSETS;
#[allow(unused_imports)]
use qsa_attention_receipt_types::QSA_ATTENTION_RECEIPT;
#[allow(unused_imports)]
use qsa_attention_receipt_types::QSA_GATE_RECEIPT;
mod mtp_extended_assets_types;
#[allow(unused_imports)]
pub(super) use mtp_extended_assets_types::Arguments;
#[allow(unused_imports)]
use mtp_extended_assets_types::MTP_EXTENDED_ASSETS;
#[allow(unused_imports)]
use mtp_extended_assets_types::MTP_S2_FULL_ASSETS;
#[allow(unused_imports)]
use mtp_extended_assets_types::MTP_S2_FULL_RECEIPT;
#[allow(unused_imports)]
use mtp_extended_assets_types::Storage;
