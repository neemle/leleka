//! Sealed PTX asset specs of the projection family (native MMVQ, IQ-type MMVQ, BF16 GEMV) with their entry-name tables,
//! and the native weight, projection matrix and address types shared by the projection planners.

use super::{AssetSpec, DeviceRef, HEAD_NATIVE_ENTRIES};

pub(super) const HEAD_IQ_ENTRIES: &[&str] = &[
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
pub(super) const BF16_ENTRIES: &[&str] = &[
    "mtp_full_mmvf32",
    "mtp_full_mmvf64",
    "mtp_full_mmvf96",
    "mtp_full_mmvf128",
    "mtp_full_mmvf160",
    "mtp_full_mmvf192",
    "mtp_full_mmvf224",
    "mtp_full_mmvf256",
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi32ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi32ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi64ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi64ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi96ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi96ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi128ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi128ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi160ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi160ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi192ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi192ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi224ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi224ELi8EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi256ELi4EEEvPKflPKtPflii"
    ),
    concat!(
        "_ZN6strata7kernels58_GLOBAL__N__d5e6e908_25_mtp_original_full_bf16_cu_55b113d026bf16_f32_mmvf_multi_",
        "kernelILi256ELi8EEEvPKflPKtPflii"
    ),
];

pub(crate) static HEAD_NATIVE: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_native.ptx",
    ptx: include_bytes!("../../mtp_original_full_head_native.ptx"),
    sha: [
        248, 32, 158, 28, 159, 191, 151, 139, 197, 123, 96, 176, 181, 246, 237, 202, 177, 144, 94, 73, 164, 171, 58,
        169, 130, 96, 78, 62, 104, 15, 164, 55,
    ],
    entries: HEAD_NATIVE_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_native.ptx (native MMVQ / q8_1 quantize)",
};
pub(crate) static HEAD_IQ: AssetSpec = AssetSpec {
    name: "mtp_original_full_head_iq.ptx",
    ptx: include_bytes!("../../mtp_original_full_head_iq.ptx"),
    sha: [
        229, 116, 82, 204, 172, 119, 42, 138, 138, 119, 37, 59, 198, 201, 100, 235, 183, 188, 97, 253, 178, 233, 117,
        39, 169, 119, 95, 140, 207, 60, 59, 159,
    ],
    entries: HEAD_IQ_ENTRIES,
    unsealed: "Original verifier asset unsealed: mtp_original_full_head_iq.ptx (IQ-type MMVQ)",
};
pub(crate) static BF16: AssetSpec = AssetSpec {
    name: "mtp_original_full_bf16.ptx",
    ptx: include_bytes!("../../mtp_original_full_bf16.ptx"),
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
pub struct OriginalVerifyNativeMatrix<'ctx> {
    pub kind: u32,
    pub buffer: DeviceRef<'ctx>,
}
/// `attn_qkv.weight`, `attn_gate.weight`, `ssm_out.weight` of one GDN layer.
pub struct OriginalVerifyGdnProjections<'ctx> {
    pub qkv: OriginalVerifyNativeMatrix<'ctx>,
    pub gate: OriginalVerifyNativeMatrix<'ctx>,
    pub out: OriginalVerifyNativeMatrix<'ctx>,
}
/// `attn_k.weight`, `attn_v.weight`, `attn_q.weight`, `attn_output.weight` of one QSA layer.
pub struct OriginalVerifyQsaProjections<'ctx> {
    pub k: OriginalVerifyNativeMatrix<'ctx>,
    pub v: OriginalVerifyNativeMatrix<'ctx>,
    pub q: OriginalVerifyNativeMatrix<'ctx>,
    pub out: OriginalVerifyNativeMatrix<'ctx>,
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
pub struct OriginalVerifyProjBinding<'ctx> {
    pub(super) gdn: Vec<OriginalVerifyGdnProjections<'ctx>>,
    pub(super) qsa: Vec<OriginalVerifyQsaProjections<'ctx>>,
}
