// Driver entry points for the Strata-prefill MoE router / shared-expert module. This file is `include!`d inside
// `ffi::driver_backed` (items only, hence no inner attributes) for access to the private symbol table. The PTX image is
// a privately pinned immutable candidate asset of `moe_prefill_batch`; no caller can supply code or an entry name.
// Launching reuses `launch_gdn_native` (generic fixed-ABI storage + adapter stream); the shared-expert dequantizers
// are the already pinned `gdn_native_batch` module (`load_gdn_native_module(true)`, `gdn_native_function`).
use crate::qwen_dispatch::moe_prefill_batch::{self as moe, MoeKernel};

impl Api {
    pub(crate) fn load_moe_prefill_module(&self) -> Result<ModuleHandle> {
        let ptx = moe::prefill_asset()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed NUL-terminated pinned PTX and the current owning context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn moe_prefill_function(
        &self,
        module: ModuleHandle,
        kernel: MoeKernel,
    ) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        // SAFETY: closed kernel-to-entry map, live retained module of the matching family, writable output pointer.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, kernel.entry().as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
}
