//! Literal Original compressed NativeHead/NativeEmbed and verification head banks.
//! These are actual numerical owners, never session or accepted-prefix certificates.
#[path = "native_head_ffi.rs"]
#[allow(unsafe_code)]
mod abi;
#[path = "native_head_mapped.rs"]
#[allow(unsafe_code)]
mod mapped;
use crate::original_gpu_schedule::{OriginalCapture, OriginalGpuStream, OriginalGraphResources, resources};
use crate::{Context, DeviceBuffer, Error, Result, SamplerParams, SamplerPath, combine};
use abi::{Arg, Command, Module};
use mapped::MappedAllocation;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

#[path = "mtp_original_native_embedding.rs"]
pub(crate) mod mtp_embedding;
pub use mtp_embedding::OriginalMtpNativeEmbedding;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod alias_tests;

mod native_asset;
use native_asset::address;
use native_asset::admission;
use native_asset::admit;
use native_asset::admit_history_prefix;
use native_asset::cmd;
use native_asset::disjoint;
use native_asset::geometry;
use native_asset::greedy_entry;
use native_asset::iq_asset;
use native_asset::native_asset;
pub use native_asset::native_embed_supported;
pub use native_asset::native_head_row_bytes;
pub use native_asset::native_head_supported;
use native_asset::sampler_asset;
use native_asset::transport;
mod head_owned;
mod projection_commands;
use projection_commands::projection_commands;
mod dispatch;
mod original_native_embed;
mod original_native_embed_rows_original_graph;
mod original_native_head_rows;
mod original_native_head_rows_drop_original_graph;
use dispatch::dispatch;
mod original_native_head_rows_original_native;
pub(crate) use original_native_head_rows_original_native::head_assets_sealed;

mod native_asset_pin_types;
use native_asset_pin_types::EmbedOwned;
use native_asset_pin_types::HeadOwned;
use native_asset_pin_types::IQ_ASSET_PIN;
use native_asset_pin_types::Kernels;
use native_asset_pin_types::NATIVE_ASSET_PIN;
pub use native_asset_pin_types::NativeEmbedFlight;
pub use native_asset_pin_types::NativeHeadDispatch;
pub use native_asset_pin_types::NativeHeadFlight;
pub use native_asset_pin_types::NativeHeadPayload;
pub use native_asset_pin_types::NativeHeadSampling;
pub use native_asset_pin_types::NativeHeadSelection;
pub use native_asset_pin_types::OriginalNativeEmbed;
pub use native_asset_pin_types::OriginalNativeEmbedRows;
pub use native_asset_pin_types::OriginalNativeHead;
pub use native_asset_pin_types::OriginalNativeHeadRows;
use native_asset_pin_types::RESERVE;
use native_asset_pin_types::SAMPLER_ASSET_PIN;
use native_asset_pin_types::SamplingScratch;
mod native_entries_types;
use native_entries_types::NATIVE_ENTRIES;
mod iq_entries_types;
use iq_entries_types::IQ_ENTRIES;
pub use iq_entries_types::NativeHeadProjectionFlight;
pub use iq_entries_types::OriginalNativeHeadGraphResources;
use iq_entries_types::SAMPLER_ENTRIES;
