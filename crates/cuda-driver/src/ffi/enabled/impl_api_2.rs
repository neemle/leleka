//! Moved out of the parent module by STRA-338: impl Api (2).

#[allow(unused_imports)]
use super::*;

impl Api {
    pub(crate) fn mmq_original_group_shared_limit(&self) -> Result<u32> {
        let library = &self._library;
        let get = symbol!(library, c"cuCtxGetDevice", unsafe extern "C" fn(*mut c_int) -> CuResult);
        let attr =
            symbol!(library, c"cuDeviceGetAttribute", unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult);
        let mut device = 0;
        let mut limit = 0;
        // SAFETY: current real Context, fixed attribute97 and live output slots.
        check("cuCtxGetDevice", unsafe { get(&mut device) })?;
        check("cuDeviceGetAttribute", unsafe { attr(&mut limit, 97, device) })?;
        u32::try_from(limit).map_err(|_| Error::InvalidDriverValue("MMQ shared capacity"))
    }
    pub(crate) fn load_mmq_original_group(&self, kind: u32) -> Result<ModuleHandle> {
        let ptx = crate::mmq::resident::original_group::asset(kind)?;
        let mut module = std::ptr::null_mut();
        // SAFETY: sealed immutable NUL asset, live current Context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn mmq_original_group_function(
        &self,
        module: ModuleHandle,
        kind: u32,
        width: u32,
        fixup: bool,
    ) -> Result<FunctionHandle> {
        let name = match (kind, width, fixup) {
            (0, 0, false) => c"leleka_original_mmq_swiglu",
            (1, 0, false) => c"leleka_original_mmq_gather",
            (2, 0, false) => c"leleka_original_mmq_gu_finite",
            (18, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (18, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (18, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (18, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (22, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (22, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (22, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (22, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (21, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (21, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (21, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (21, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (23, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (23, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (23, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (23, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (20, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (20, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (20, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (20, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (42, 8, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 8, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 16, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 16, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 24, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 24, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 32, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 32, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 40, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 40, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 48, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 48, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 64, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 64, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 80, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 80, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 96, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 96, true) => c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
            (42, 112, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 112, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (42, 128, false) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (42, 128, true) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            _ => return Err(Error::InvalidProjectionShape),
        };
        let mut f = std::ptr::null_mut();
        // SAFETY: closed literal Original template symbols only.
        check("cuModuleGetFunction", unsafe { (self.get_function)(&mut f, module.0 as *mut c_void, name.as_ptr()) })?;
        FunctionHandle::qwen_success(f as usize)
    }
    pub(crate) fn launch_mmq_original_gather(
        &self,
        f: FunctionHandle,
        words: u32,
        args: &mut MmqOriginalGatherArguments,
    ) -> Result<()> {
        if words == 0 || words > 172800 {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: literal Original copy16 block256, complete genuine same
        // Context input loans plus actual bank destination retained to drain.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                f.0 as *mut c_void,
                words.div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn launch_mmq_original_group_helper(
        &self,
        f: FunctionHandle,
        words: u32,
        args: &mut MmqResidentArguments,
    ) -> Result<()> {
        if words == 0 || words > 209715200 {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: same integer helper kernel, closed admitted bank extent
        // <=8192*10*2560 F32 words, retained through unchanged final drain.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                f.0 as *mut c_void,
                words.div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
}
