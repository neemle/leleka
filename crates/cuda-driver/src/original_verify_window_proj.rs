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
use super::kernels::{A, ArenaMap, AssetSpec, Launch};
use super::window_plan::{gdn_index, qsa_index};
use super::window_record::{Projection, QuantSource, Rows};
use crate::native_head::native_head_row_bytes;
use crate::{Context, DeviceBuffer};
use crate::{Error, NativeHeadDispatch, Result};

#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;

const HEAD_NATIVE_ENTRIES: &[&str] = &[
    "head_quant",
    "head_n2_s0",
    "head_n2_s1",
    "head_n2_t2_large",
    "head_n2_t2_small",
    "head_n2_t2_upstream",
    "head_n2_t3_large",
    "head_n2_t3_small",
    "head_n2_t3_upstream",
    "head_n2_t4_large",
    "head_n2_t4_small",
    "head_n2_t4_upstream",
    "head_n2_t5_large",
    "head_n2_t5_small",
    "head_n2_t5_upstream",
    "head_n2_t6_large",
    "head_n2_t6_small",
    "head_n2_t6_upstream",
    "head_n2_t7_large",
    "head_n2_t7_small",
    "head_n2_t7_upstream",
    "head_n2_t8_large",
    "head_n2_t8_small",
    "head_n2_t8_upstream",
    "head_n6_s0",
    "head_n6_s1",
    "head_n6_t2_large",
    "head_n6_t2_small",
    "head_n6_t2_upstream",
    "head_n6_t3_large",
    "head_n6_t3_small",
    "head_n6_t3_upstream",
    "head_n6_t4_large",
    "head_n6_t4_small",
    "head_n6_t4_upstream",
    "head_n6_t5_large",
    "head_n6_t5_small",
    "head_n6_t5_upstream",
    "head_n6_t6_large",
    "head_n6_t6_small",
    "head_n6_t6_upstream",
    "head_n6_t7_large",
    "head_n6_t7_small",
    "head_n6_t7_upstream",
    "head_n6_t8_large",
    "head_n6_t8_small",
    "head_n6_t8_upstream",
    "head_n8_s0",
    "head_n8_s1",
    "head_n8_t2_large",
    "head_n8_t2_small",
    "head_n8_t2_upstream",
    "head_n8_t3_large",
    "head_n8_t3_small",
    "head_n8_t3_upstream",
    "head_n8_t4_large",
    "head_n8_t4_small",
    "head_n8_t4_upstream",
    "head_n8_t5_large",
    "head_n8_t5_small",
    "head_n8_t5_upstream",
    "head_n8_t6_large",
    "head_n8_t6_small",
    "head_n8_t6_upstream",
    "head_n8_t7_large",
    "head_n8_t7_small",
    "head_n8_t7_upstream",
    "head_n8_t8_large",
    "head_n8_t8_small",
    "head_n8_t8_upstream",
    "head_n20_s0",
    "head_n20_s1",
    "head_n20_t2_large",
    "head_n20_t2_small",
    "head_n20_t2_upstream",
    "head_n20_t3_large",
    "head_n20_t3_small",
    "head_n20_t3_upstream",
    "head_n20_t4_large",
    "head_n20_t4_small",
    "head_n20_t4_upstream",
    "head_n20_t5_large",
    "head_n20_t5_small",
    "head_n20_t5_upstream",
    "head_n20_t6_large",
    "head_n20_t6_small",
    "head_n20_t6_upstream",
    "head_n20_t7_large",
    "head_n20_t7_small",
    "head_n20_t7_upstream",
    "head_n20_t8_large",
    "head_n20_t8_small",
    "head_n20_t8_upstream",
    "head_n11_s0",
    "head_n11_s1",
    "head_n11_t2_large",
    "head_n11_t2_small",
    "head_n11_t2_upstream",
    "head_n11_t3_large",
    "head_n11_t3_small",
    "head_n11_t3_upstream",
    "head_n11_t4_large",
    "head_n11_t4_small",
    "head_n11_t4_upstream",
    "head_n11_t5_large",
    "head_n11_t5_small",
    "head_n11_t5_upstream",
    "head_n11_t6_large",
    "head_n11_t6_small",
    "head_n11_t6_upstream",
    "head_n11_t7_large",
    "head_n11_t7_small",
    "head_n11_t7_upstream",
    "head_n11_t8_large",
    "head_n11_t8_small",
    "head_n11_t8_upstream",
    "head_n12_s0",
    "head_n12_s1",
    "head_n12_t2_large",
    "head_n12_t2_small",
    "head_n12_t2_upstream",
    "head_n12_t3_large",
    "head_n12_t3_small",
    "head_n12_t3_upstream",
    "head_n12_t4_large",
    "head_n12_t4_small",
    "head_n12_t4_upstream",
    "head_n12_t5_large",
    "head_n12_t5_small",
    "head_n12_t5_upstream",
    "head_n12_t6_large",
    "head_n12_t6_small",
    "head_n12_t6_upstream",
    "head_n12_t7_large",
    "head_n12_t7_small",
    "head_n12_t7_upstream",
    "head_n12_t8_large",
    "head_n12_t8_small",
    "head_n12_t8_upstream",
    "head_n13_s0",
    "head_n13_s1",
    "head_n13_t2_large",
    "head_n13_t2_small",
    "head_n13_t2_upstream",
    "head_n13_t3_large",
    "head_n13_t3_small",
    "head_n13_t3_upstream",
    "head_n13_t4_large",
    "head_n13_t4_small",
    "head_n13_t4_upstream",
    "head_n13_t5_large",
    "head_n13_t5_small",
    "head_n13_t5_upstream",
    "head_n13_t6_large",
    "head_n13_t6_small",
    "head_n13_t6_upstream",
    "head_n13_t7_large",
    "head_n13_t7_small",
    "head_n13_t7_upstream",
    "head_n13_t8_large",
    "head_n13_t8_small",
    "head_n13_t8_upstream",
    "head_n14_s0",
    "head_n14_s1",
    "head_n14_t2_large",
    "head_n14_t2_small",
    "head_n14_t2_upstream",
    "head_n14_t3_large",
    "head_n14_t3_small",
    "head_n14_t3_upstream",
    "head_n14_t4_large",
    "head_n14_t4_small",
    "head_n14_t4_upstream",
    "head_n14_t5_large",
    "head_n14_t5_small",
    "head_n14_t5_upstream",
    "head_n14_t6_large",
    "head_n14_t6_small",
    "head_n14_t6_upstream",
    "head_n14_t7_large",
    "head_n14_t7_small",
    "head_n14_t7_upstream",
    "head_n14_t8_large",
    "head_n14_t8_small",
    "head_n14_t8_upstream",
    "head_n23_s0",
    "head_n23_s1",
    "head_n23_t2_large",
    "head_n23_t2_small",
    "head_n23_t2_upstream",
    "head_n23_t3_large",
    "head_n23_t3_small",
    "head_n23_t3_upstream",
    "head_n23_t4_large",
    "head_n23_t4_small",
    "head_n23_t4_upstream",
    "head_n23_t5_large",
    "head_n23_t5_small",
    "head_n23_t5_upstream",
    "head_n23_t6_large",
    "head_n23_t6_small",
    "head_n23_t6_upstream",
    "head_n23_t7_large",
    "head_n23_t7_small",
    "head_n23_t7_upstream",
    "head_n23_t8_large",
    "head_n23_t8_small",
    "head_n23_t8_upstream",
    "head_n42_s0",
    "head_n42_s1",
    "head_n42_t2_large",
    "head_n42_t2_small",
    "head_n42_t2_upstream",
    "head_n42_t3_large",
    "head_n42_t3_small",
    "head_n42_t3_upstream",
    "head_n42_t4_large",
    "head_n42_t4_small",
    "head_n42_t4_upstream",
    "head_n42_t5_large",
    "head_n42_t5_small",
    "head_n42_t5_upstream",
    "head_n42_t6_large",
    "head_n42_t6_small",
    "head_n42_t6_upstream",
    "head_n42_t7_large",
    "head_n42_t7_small",
    "head_n42_t7_upstream",
    "head_n42_t8_large",
    "head_n42_t8_small",
    "head_n42_t8_upstream",
];
const HEAD_IQ_ENTRIES: &[&str] = &[
    "head_i7_old",
    "head_i16_old",
    "head_i16_c1",
    "head_i16_c2",
    "head_i16_c4",
    "head_i16_c8",
    "head_i17_old",
    "head_i17_c1",
    "head_i17_c2",
    "head_i17_c4",
    "head_i17_c8",
    "head_i18_old",
    "head_i18_c1",
    "head_i18_c2",
    "head_i18_c4",
    "head_i18_c8",
    "head_i21_old",
    "head_i21_c1",
    "head_i21_c2",
    "head_i21_c4",
    "head_i21_c8",
    "head_i22_old",
    "head_i22_c1",
    "head_i22_c2",
    "head_i22_c4",
    "head_i22_c8",
    "head_i29_old",
    "head_i29_c1",
    "head_i29_c2",
    "head_i29_c4",
    "head_i29_c8",
];
const BF16_ENTRIES: &[&str] = &[
    "mtp_full_mmvf32",
    "mtp_full_mmvf64",
    "mtp_full_mmvf96",
    "mtp_full_mmvf128",
    "mtp_full_mmvf160",
    "mtp_full_mmvf192",
    "mtp_full_mmvf224",
    "mtp_full_mmvf256",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi32ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi32ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi64ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi64ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi96ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi96ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi128ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi128ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi160ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi160ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi192ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi192ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi224ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi224ELi8EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi256ELi4EEEvPKflPKtPflii",
    "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_kernelILi256ELi8EEEvPKflPKtPflii",
];

pub(crate) static HEAD_NATIVE: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_native.ptx",
    ptx: include_bytes!("mtp_original_full_head_native.ptx"),
    sha: [
        248, 32, 158, 28, 159, 191, 151, 139, 197, 123, 96, 176, 181, 246, 237, 202, 177, 144, 94, 73, 164, 171, 58,
        169, 130, 96, 78, 62, 104, 15, 164, 55,
    ],
    entries: HEAD_NATIVE_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_native.ptx (native MMVQ / q8_1 quantize)",
};
pub(crate) static HEAD_IQ: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_iq.ptx",
    ptx: include_bytes!("mtp_original_full_head_iq.ptx"),
    sha: [
        229, 116, 82, 204, 172, 119, 42, 138, 138, 119, 37, 59, 198, 201, 100, 235, 183, 188, 97, 253, 178, 233, 117,
        39, 169, 119, 95, 140, 207, 60, 59, 159,
    ],
    entries: HEAD_IQ_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_iq.ptx (IQ-type MMVQ)",
};
pub(crate) static BF16: AssetSpec = AssetSpec {
    name: "mtp_original_full_bf16.ptx",
    ptx: include_bytes!("mtp_original_full_bf16.ptx"),
    sha: [
        161, 109, 252, 252, 154, 73, 204, 171, 37, 216, 3, 2, 147, 213, 130, 111, 143, 117, 226, 134, 143, 174, 27,
        108, 76, 239, 112, 107, 109, 252, 61, 8,
    ],
    entries: BF16_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_bf16.ptx (bf16 MMVF)",
};

/// A native (GGUF-format) projection weight: the ggml type id and the device address of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeWeight {
    pub ty: u32,
    pub data: u64,
}

/// One native projection weight with its buffer, as the runtime hands it over.
pub struct OriginalVerifyNativeMatrix<'a, 'ctx> {
    pub kind: u32,
    pub buffer: &'a DeviceBuffer<'ctx>,
}
/// `attn_qkv.weight`, `attn_gate.weight`, `ssm_out.weight` of one GDN layer.
pub struct OriginalVerifyGdnProjections<'a, 'ctx> {
    pub qkv: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub gate: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub out: OriginalVerifyNativeMatrix<'a, 'ctx>,
}
/// `attn_k.weight`, `attn_v.weight`, `attn_q.weight`, `attn_output.weight` of one QSA layer.
pub struct OriginalVerifyQsaProjections<'a, 'ctx> {
    pub k: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub v: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub q: OriginalVerifyNativeMatrix<'a, 'ctx>,
    pub out: OriginalVerifyNativeMatrix<'a, 'ctx>,
}
/// Addresses of a GDN layer's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnProjectionAddrs {
    pub qkv: NativeWeight,
    pub gate: NativeWeight,
    pub out: NativeWeight,
}
/// Addresses of a QSA layer's projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QsaProjectionAddrs {
    pub k: NativeWeight,
    pub v: NativeWeight,
    pub q: NativeWeight,
    pub out: NativeWeight,
}

/// The 36 GDN and 12 QSA layers' native projection matrices (the Original `native_of(...)` weights).
/// Sizes are exact: `n_out` rows of `native_head_row_bytes(kind, n_in)`.
pub struct OriginalVerifyProjBinding<'a, 'ctx> {
    gdn: Vec<OriginalVerifyGdnProjections<'a, 'ctx>>,
    qsa: Vec<OriginalVerifyQsaProjections<'a, 'ctx>>,
}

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
#[path = "original_verify_window_proj/admit_matrix_fn.rs"]
mod admit_matrix_fn;
#[allow(unused_imports)]
use admit_matrix_fn::admit_matrix;
