//! Shared projection primitives of the Verifier window (child of `original_verify`): the
//! Original `native_quantize_q8_1`, `native_mmvq` (every GGUF type the target carries) and
//! `bf16_gemv_fp32_mmvf(_multi)` as launch plans over sealed assets. Pure: addresses in,
//! `Launch`es out. Every family producer (GDN/QSA mixers, router, shared expert, head)
//! builds its matrix products from here, so the arithmetic is the Original kernel's.
//!
//! * quantize: `native_quantize_q8_1(x, xq, n_in, rows)` is ONE `head_quant` launch over
//!   `rows * n_in` contiguous elements (a 32-element block never straddles a row).
//! * mmvq: the head dispatch (`head_n{type}_*`, 1..=8 columns, IQ kinds through `head_i*`)
//!   with the activation rows `n_in/32*36` bytes apart and outputs `n_out` floats apart.
//! * bf16 gemv: `mtp_full_mmvf{B}` for one row, the `_multi_kernel<B, 4|8>` instantiation
//!   for 2..=8 rows (the weight row read once, every row its single-row order).
use super::OriginalVerifyGeometry;
use super::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use super::window_plan::{gdn_index, qsa_index};
use super::window_record::{Projection, QuantSource, Rows};
use crate::native_head::native_head_row_bytes;
use crate::{Context, DeviceRef};
use crate::{Error, NativeHeadDispatch, Result};

#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;

#[cfg(test)]
#[path = "original_verify_window_proj/tests.rs"]
mod tests;

#[path = "original_verify_window_proj/q8_1_row_bytes.rs"]
mod q8_1_row_bytes;
pub(crate) use q8_1_row_bytes::is_iq_kind;
#[cfg(test)]
pub(crate) use q8_1_row_bytes::mmvf_block_size;
pub(crate) use q8_1_row_bytes::mmvq_assets;
pub(crate) use q8_1_row_bytes::native_matrix_bytes;
pub(crate) use q8_1_row_bytes::plan_bf16_gemv;
pub(crate) use q8_1_row_bytes::plan_mmvq;
pub(crate) use q8_1_row_bytes::plan_quantize_q8_1;
pub(crate) use q8_1_row_bytes::plan_window_mmvq;
pub(crate) use q8_1_row_bytes::plan_window_quantize;
pub(crate) use q8_1_row_bytes::q8_1_row_bytes;
pub(crate) use q8_1_row_bytes::{Bf16GemvExtents, MmvqExtents, StridedRows, WindowProjectionSite};
#[path = "original_verify_window_proj/admit_matrix.rs"]
mod admit_matrix;

#[path = "original_verify_window_proj/head_native_entries_types.rs"]
mod head_native_entries_types;
use head_native_entries_types::HEAD_NATIVE_ENTRIES;
#[path = "original_verify_window_proj/head_iq_entries_types.rs"]
mod head_iq_entries_types;
pub(crate) use head_iq_entries_types::BF16;
use head_iq_entries_types::BF16_ENTRIES;
pub(crate) use head_iq_entries_types::GdnProjectionAddrs;
pub(crate) use head_iq_entries_types::HEAD_IQ;
pub(crate) use head_iq_entries_types::HEAD_NATIVE;
pub(crate) use head_iq_entries_types::NativeWeight;
pub use head_iq_entries_types::OriginalVerifyGdnProjections;
pub use head_iq_entries_types::OriginalVerifyNativeMatrix;
pub use head_iq_entries_types::OriginalVerifyProjBinding;
pub use head_iq_entries_types::OriginalVerifyQsaProjections;
pub(crate) use head_iq_entries_types::QsaProjectionAddrs;
