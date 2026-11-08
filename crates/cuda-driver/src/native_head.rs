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

mod native_asset_fn;
#[allow(unused_imports)]
use native_asset_fn::address;
#[allow(unused_imports)]
use native_asset_fn::admission;
#[allow(unused_imports)]
use native_asset_fn::admit;
#[allow(unused_imports)]
use native_asset_fn::admit_history_prefix;
#[allow(unused_imports)]
use native_asset_fn::cmd;
#[allow(unused_imports)]
use native_asset_fn::disjoint;
#[allow(unused_imports)]
use native_asset_fn::geometry;
#[allow(unused_imports)]
use native_asset_fn::greedy_entry;
#[allow(unused_imports)]
use native_asset_fn::iq_asset;
#[allow(unused_imports)]
use native_asset_fn::native_asset;
#[allow(unused_imports)]
pub use native_asset_fn::native_embed_supported;
#[allow(unused_imports)]
pub use native_asset_fn::native_head_row_bytes;
#[allow(unused_imports)]
pub use native_asset_fn::native_head_supported;
#[allow(unused_imports)]
use native_asset_fn::sampler_asset;
#[allow(unused_imports)]
use native_asset_fn::transport;
mod impl_headowned;
mod projection_commands_fn;
#[allow(unused_imports)]
use projection_commands_fn::projection_commands;
mod dispatch_fn;
mod impl_drop_for_originalnativeheadrows;
mod impl_originalgraphresources_for_originalnativeem;
mod impl_originalnativeembed;
mod impl_originalnativeheadrows;
#[allow(unused_imports)]
use dispatch_fn::dispatch;
mod impl_originalnativeheadgraphresources_for_origin;
#[allow(unused_imports)]
pub(crate) use impl_originalnativeheadgraphresources_for_origin::head_assets_sealed;

mod native_asset_pin_types;
#[allow(unused_imports)]
use native_asset_pin_types::EmbedOwned;
#[allow(unused_imports)]
use native_asset_pin_types::HeadOwned;
#[allow(unused_imports)]
use native_asset_pin_types::IQ_ASSET_PIN;
#[allow(unused_imports)]
use native_asset_pin_types::Kernels;
#[allow(unused_imports)]
use native_asset_pin_types::NATIVE_ASSET_PIN;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeEmbedFlight;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeHeadDispatch;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeHeadFlight;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeHeadPayload;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeHeadSampling;
#[allow(unused_imports)]
pub use native_asset_pin_types::NativeHeadSelection;
#[allow(unused_imports)]
pub use native_asset_pin_types::OriginalNativeEmbed;
#[allow(unused_imports)]
pub use native_asset_pin_types::OriginalNativeEmbedRows;
#[allow(unused_imports)]
pub use native_asset_pin_types::OriginalNativeHead;
#[allow(unused_imports)]
pub use native_asset_pin_types::OriginalNativeHeadRows;
#[allow(unused_imports)]
use native_asset_pin_types::RESERVE;
#[allow(unused_imports)]
use native_asset_pin_types::SAMPLER_ASSET_PIN;
#[allow(unused_imports)]
use native_asset_pin_types::SamplingScratch;
mod native_entries_types;
#[allow(unused_imports)]
use native_entries_types::NATIVE_ENTRIES;
mod iq_entries_types;
#[allow(unused_imports)]
use iq_entries_types::IQ_ENTRIES;
#[allow(unused_imports)]
pub use iq_entries_types::NativeHeadProjectionFlight;
#[allow(unused_imports)]
pub use iq_entries_types::OriginalNativeHeadGraphResources;
#[allow(unused_imports)]
use iq_entries_types::SAMPLER_ENTRIES;
