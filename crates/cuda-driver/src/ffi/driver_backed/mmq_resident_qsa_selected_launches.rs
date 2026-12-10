//! Real-driver loads and launches of the resident MMQ pipeline (SwiGLU, quantize, project, fixup), the QSA selected
//! gather kernels and the Qwen asset modules (load_qwen_module, qwen_function).

use super::{
    Api, Error, FunctionHandle, MmqArguments, MmqFixupArguments, MmqOriginalSwigluArguments, MmqQuantArguments,
    MmqResidentArguments, ModuleHandle, QsaSelectedArguments, Result, c_void, check,
};

impl Api {
    pub(crate) fn launch_mmq_original_swiglu(
        &self,
        f: FunctionHandle,
        rows: u32,
        args: &mut MmqOriginalSwigluArguments,
    ) -> Result<()> {
        if !(1..=81920).contains(&rows) {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: admitted closed whole GU/H roles; literal Original block256 grid.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                f.0 as *mut c_void,
                (rows * crate::mmq::resident::original_group::GroupWidths::active().ff()).div_ceil(256),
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
    pub(crate) fn load_mmq_resident(&self) -> Result<ModuleHandle> {
        let ptx = crate::mmq::resident::asset()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: exact pinned immutable NUL PTX, current live Context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn mmq_resident_function(&self, module: ModuleHandle, kind: u8) -> Result<FunctionHandle> {
        let name = match kind {
            0 => c"leleka_mmq_zero",
            1 => c"leleka_mmq_finite",
            2 => c"leleka_mmq_gather",
            _ => return Err(Error::InvalidProjectionShape),
        };
        let mut f = std::ptr::null_mut();
        // SAFETY: closed three-entry name map, actual retained helper module.
        check("cuModuleGetFunction", unsafe { (self.get_function)(&mut f, module.0 as *mut c_void, name.as_ptr()) })?;
        FunctionHandle::qwen_success(f as usize)
    }
    pub(crate) fn launch_mmq_resident(
        &self,
        f: FunctionHandle,
        words: u32,
        args: &mut MmqResidentArguments,
    ) -> Result<()> {
        if words == 0 || words > 33554432 {
            return Err(Error::InvalidProjectionShape);
        }
        // SAFETY: fixed helper ABI, block256, checked complete capacity, stable args through sync.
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
    pub(crate) fn quantize_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        args: &mut MmqQuantArguments,
    ) -> Result<()> {
        // SAFETY: exact closed upstream quantizer ABI, complete disjoint extents, stable args through sync.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                l.tokens,
                l.padded_columns / 512,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn project_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        grid: u32,
        args: &mut MmqArguments,
    ) -> Result<()> {
        // SAFETY: exact closed upstream mul ABI and original shared geometry; args retained through sync.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid,
                1,
                1,
                32,
                8,
                1,
                l.shared,
                std::ptr::null_mut(),
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn fixup_mmq(&self, function: FunctionHandle, grid: u32, args: &mut MmqFixupArguments) -> Result<()> {
        // SAFETY: closed fixed 13-param ABI, actual same scratch/result after completed mul; args retained through
        // sync.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid,
                4,
                1,
                32,
                4,
                1,
                0,
                std::ptr::null_mut(),
                args.parameters(),
                std::ptr::null_mut(),
            )
        })
    }

    // Numerical qualification loader exists only in a libtest ELF.
    // Immutable candidate bytes are statically pinned; no external executable input.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn load_gr_batch_preview_module(&self) -> Result<ModuleHandle> {
        let ptx = crate::qwen_ffi::gr_batch_preview_ptx()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed NUL-terminated immutable proof PTX, current owner context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn load_qsa_selected(&self) -> Result<ModuleHandle> {
        let ptx = crate::qsa_selected_kv::asset()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed privately pinned NUL-terminated PTX, current owning Context.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn qsa_selected_function(&self, module: ModuleHandle, gather: bool) -> Result<FunctionHandle> {
        let name = if gather { c"leleka_qsa_selected_gather" } else { c"leleka_qsa_selected_scatter" };
        let mut function = std::ptr::null_mut();
        // SAFETY: two fixed entry names, live retained module and writable out pointer.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, name.as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
    pub(crate) fn launch_qsa_selected(
        &self,
        function: FunctionHandle,
        count: u32,
        args: &mut QsaSelectedArguments,
    ) -> Result<()> {
        if !(1..=2051).contains(&count) {
            return Err(Error::InvalidQwenShape);
        }
        // SAFETY: closed seven-argument byte ABI; fixed 256 threads and checked count.
        // Owned argument storage and buffers survive final sync/restore.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                (count * 1024).div_ceil(256),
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
    pub(crate) fn load_qwen_module(&self, asset: &crate::qwen_ffi::Asset) -> Result<ModuleHandle> {
        asset.validate(asset.operation)?;
        let mut module = std::ptr::null_mut();
        // SAFETY: validated immutable closed-map NUL-terminated PTX and
        // current owning context. No caller can supply this asset.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(asset.ptx).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    pub(crate) fn qwen_function(
        &self,
        module: ModuleHandle,
        operation: crate::qwen_ffi::Operation,
    ) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        // SAFETY: live private module, fixed operation-to-entry map and
        // writable output. No external symbol resolver is exposed.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, operation.entry().as_ptr())
        })?;
        FunctionHandle::qwen_success(function as usize)
    }
}
