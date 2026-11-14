// Driver entry points for the Strata T1 fused-GDN module. This file is `include!`d inside `ffi::driver_backed` (items
// only, hence no inner attributes) for access to the private symbol table. The PTX image is a privately pinned
// immutable candidate asset of `gdn_fused_t1`; no caller can supply code or an entry name. Launching reuses
// `launch_gdn_native` (generic fixed-ABI storage; this program runs on the context's default stream).
use crate::qwen_dispatch::gdn_fused_t1::{self as fused, FusedKernel};

impl Api {
    pub(crate) fn load_gdn_fused_t1_module(&self) -> Result<ModuleHandle> {
        let ptx = fused::fused_asset()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed NUL-terminated pinned PTX and the current owning context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn gdn_fused_t1_function(
        &self,
        module: ModuleHandle,
        kernel: FusedKernel,
    ) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        // SAFETY: closed kernel-to-entry map, live retained module of the matching family, writable output pointer.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, kernel.entry().as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
}
