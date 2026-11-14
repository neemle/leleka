// Driver entry points for the Strata-prefill GDN module and the native FP16
// dequantization module. This file is `include!`d inside `ffi::driver_backed` (items
// only, hence no inner attributes) for access to the private symbol table.
// Both PTX images are privately pinned immutable candidate assets of
// `gdn_native_batch`; no caller can supply code or an entry name.
use crate::qwen_dispatch::gdn_native_batch::{self as batch, Kernel};

fn nonzero_geometry(grid: [u32; 3], block: [u32; 3]) -> Result<()> {
    if grid.contains(&0) || block.contains(&0) {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

impl Api {
    pub(crate) fn load_gdn_native_module(&self, dequant: bool) -> Result<ModuleHandle> {
        let ptx = if dequant {
            batch::dequant_asset()?
        } else {
            batch::prefill_asset()?
        };
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed NUL-terminated pinned PTX and the current owning context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn gdn_native_function(
        &self,
        module: ModuleHandle,
        kernel: Kernel,
    ) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        // SAFETY: closed kernel-to-entry map, live retained module of the matching
        // family, writable output pointer.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, kernel.entry().as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
    pub(crate) fn launch_gdn_native(
        &self,
        function: FunctionHandle,
        stream: batch::GdnStream,
        geometry: batch::GdnGeometry,
        args: &mut GdnPrefillArguments,
    ) -> Result<()> {
        let batch::GdnGeometry { grid, block } = geometry;
        nonzero_geometry(grid, block)?;
        // SAFETY: geometry and parameter list are derived from the closed kernel
        // table and admitted extents; the owned argument storage survives the
        // final synchronize. `stream` is the adapter-owned stream (or the default
        // stream) of this context, minted only inside the driver crate.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                stream.address() as *mut c_void,
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
}
