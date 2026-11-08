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
use crate::{Context, DeviceBuffer};
use crate::{Error, NativeHeadDispatch, Result};

#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;

#[cfg(test)]
#[path = "original_verify_window_proj/tests.rs"]
mod tests;

#[path = "original_verify_window_proj/q8_1_row_bytes_fn.rs"]
mod q8_1_row_bytes_fn;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::is_iq_kind;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::mmvf_block_size;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::mmvq_asset;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::mmvq_assets;
#[allow(unused_imports)]
use q8_1_row_bytes_fn::multi_entry;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::native_matrix_bytes;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::plan_bf16_gemv;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::plan_mmvq;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::plan_quantize_q8_1;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::plan_window_mmvq;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::plan_window_quantize;
#[allow(unused_imports)]
use q8_1_row_bytes_fn::projection_first_row;
#[allow(unused_imports)]
use q8_1_row_bytes_fn::projection_shape;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::q8_1_row_bytes;
#[allow(unused_imports)]
use q8_1_row_bytes_fn::quant_source_span;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::quant_source_width;
#[allow(unused_imports)]
use q8_1_row_bytes_fn::single_entry;
#[allow(unused_imports)]
pub(crate) use q8_1_row_bytes_fn::{Bf16GemvExtents, MmvqExtents, StridedRows, WindowProjectionSite};
#[path = "original_verify_window_proj/admit_matrix_fn.rs"]
mod admit_matrix_fn;
#[allow(unused_imports)]
use admit_matrix_fn::admit_matrix;

#[path = "original_verify_window_proj/head_native_entries_types.rs"]
mod head_native_entries_types;
#[allow(unused_imports)]
use head_native_entries_types::HEAD_NATIVE_ENTRIES;
#[path = "original_verify_window_proj/head_iq_entries_types.rs"]
mod head_iq_entries_types;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::BF16;
#[allow(unused_imports)]
use head_iq_entries_types::BF16_ENTRIES;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::GdnProjectionAddrs;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::HEAD_IQ;
#[allow(unused_imports)]
use head_iq_entries_types::HEAD_IQ_ENTRIES;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::HEAD_NATIVE;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::NativeWeight;
#[allow(unused_imports)]
pub use head_iq_entries_types::OriginalVerifyGdnProjections;
#[allow(unused_imports)]
pub use head_iq_entries_types::OriginalVerifyNativeMatrix;
#[allow(unused_imports)]
pub use head_iq_entries_types::OriginalVerifyProjBinding;
#[allow(unused_imports)]
pub use head_iq_entries_types::OriginalVerifyQsaProjections;
#[allow(unused_imports)]
pub(crate) use head_iq_entries_types::QsaProjectionAddrs;
