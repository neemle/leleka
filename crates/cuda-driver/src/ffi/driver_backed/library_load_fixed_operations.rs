//! Loads libcuda.so.1 and resolves the sixteen fixed driver symbols into the Api (dlopen, no CUDA toolkit needed),
//! plus the fixed-operation and Q6 batch module loads, function lookup and the launch_qwen entry point.

use super::{
    Api, COMMON_QUANTIZER_PTX, ContextCreateV2, ContextDestroyV2, ContextPopCurrentV2, ContextPushCurrentV2,
    ContextSynchronize, DeviceGet, DriverGetVersion, Error, FIXED_PTX, FixedOperation, FunctionHandle, Init,
    LaunchKernel, Library, MATVEC_PTX, MemAllocV2, MemFreeV2, MemcpyDtoDV2, MemcpyDtoHV2, MemcpyHtoDV2, MemsetD8V2,
    ModuleGetFunction, ModuleHandle, ModuleLoadData, ModuleUnload, Q5_K_PTX, Q6_K_PTX, Q6ProjectionArguments,
    Q8QuantizeArguments, Result, StreamSynchronizeRaw, c_void, check, projection_entry, projection_ptx,
    validate_projection_ptx,
};

mod fixed_selectors;
use fixed_selectors::{fixed_entry, fixed_ptx};

/// The operations whose PTX is a closed asset family, checked for its encoding before the driver sees it.
fn is_projection_family(operation: FixedOperation) -> bool {
    matches!(
        operation,
        FixedOperation::CommonQuantize
            | FixedOperation::GroupedSwiglu
            | FixedOperation::GroupedDownIq4
            | FixedOperation::GroupedDownQ2
            | FixedOperation::GroupedIq3
            | FixedOperation::GroupedIq2
            | FixedOperation::GroupedIq3S
            | FixedOperation::GroupedIq4Xs
            | FixedOperation::GroupedIq3SNc4
            | FixedOperation::GroupedIq4XsNc4
            | FixedOperation::Projection(_)
            | FixedOperation::Q6K
            | FixedOperation::Q6KQuantize
            | FixedOperation::Q6KProject
    )
}

impl Api {
    pub(crate) fn launch_qwen(
        &self,
        function: FunctionHandle,
        operation: crate::qwen_ffi::Operation,
        arguments: &mut crate::qwen_ffi::Arguments,
    ) -> Result<()> {
        let layout = arguments.layout();
        let _ = operation;
        // SAFETY: fixed qualified function/geometry, validated complete
        // extents/aliases/ownership and stable raw-owned typed scalars.
        // Caller syncs every launch attempt and retains on uncertainty.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                layout.grid,
                layout.grid_y,
                layout.grid_z,
                layout.block,
                layout.block_y,
                1,
                layout.shared_bytes,
                std::ptr::null_mut(),
                arguments.parameters(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn load() -> Result<Self> {
        // SAFETY: fixed NUL-terminated soname and immediate local lookup.
        let handle = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(Error::LibraryUnavailable);
        }
        Self::resolve(Library(handle))
    }
    pub(super) fn resolve(library: Library) -> Result<Self> {
        // Evaluation order preserves all sixteen pre-init resolutions.
        // The library moves only after every fallible symbol check.
        Ok(Self {
            init: symbol!(library, c"cuInit", Init),
            version: symbol!(library, c"cuDriverGetVersion", DriverGetVersion),
            device: symbol!(library, c"cuDeviceGet", DeviceGet),
            create: symbol!(library, c"cuCtxCreate_v2", ContextCreateV2),
            destroy: symbol!(library, c"cuCtxDestroy_v2", ContextDestroyV2),
            push: symbol!(library, c"cuCtxPushCurrent_v2", ContextPushCurrentV2),
            pop: symbol!(library, c"cuCtxPopCurrent_v2", ContextPopCurrentV2),
            synchronize: symbol!(library, c"cuCtxSynchronize", ContextSynchronize),
            stream_synchronize: symbol!(library, c"cuStreamSynchronize", StreamSynchronizeRaw),
            allocate: symbol!(library, c"cuMemAlloc_v2", MemAllocV2),
            free: symbol!(library, c"cuMemFree_v2", MemFreeV2),
            copy_from: symbol!(library, c"cuMemcpyHtoD_v2", MemcpyHtoDV2),
            copy_to: symbol!(library, c"cuMemcpyDtoH_v2", MemcpyDtoHV2),
            copy_moe_down: symbol!(library, c"cuMemcpyDtoD_v2", MemcpyDtoDV2),
            zero: symbol!(library, c"cuMemsetD8_v2", MemsetD8V2),
            load_module: symbol!(library, c"cuModuleLoadData", ModuleLoadData),
            get_function: symbol!(library, c"cuModuleGetFunction", ModuleGetFunction),
            unload_module: symbol!(library, c"cuModuleUnload", ModuleUnload),
            launch_kernel: symbol!(library, c"cuLaunchKernel", LaunchKernel),
            _library: library,
        })
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn load_q6_batch_preview(&self) -> Result<ModuleHandle> {
        let bytes = crate::qwen_ffi::q6_batch_preview_ptx()?;
        let mut module = std::ptr::null_mut();
        // SAFETY: fixed immutable pinned candidate bytes, NUL terminated,
        // current owned context and writable private opaque output.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(bytes).as_ptr().cast())
        })?;
        ModuleHandle::qwen_success(module as usize)
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn quantize_q6_batch(
        &self,
        function: FunctionHandle,
        grid: u32,
        tokens: u32,
        arguments: &mut Q8QuantizeArguments,
    ) -> Result<()> {
        // SAFETY: checked whole matrix spans/context and fixed candidate
        // entry; raw-owned arguments survive synchronization by caller.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid,
                tokens,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                std::ptr::null_mut(),
            )
        })
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn project_q6_batch(
        &self,
        function: FunctionHandle,
        grid: u32,
        tokens: u32,
        arguments: &mut Q6ProjectionArguments,
    ) -> Result<()> {
        // SAFETY: checked unchanged weights and whole Q8_1/output matrix
        // spans; scalar geometry except grid_y; retained typed arguments.
        check("cuLaunchKernel", unsafe {
            (self.launch_kernel)(
                function.0 as *mut c_void,
                grid,
                tokens,
                1,
                32,
                4,
                1,
                0,
                std::ptr::null_mut(),
                (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                std::ptr::null_mut(),
            )
        })
    }
    pub(crate) fn load_fixed_module(&self, operation: FixedOperation) -> Result<ModuleHandle> {
        let bytes = fixed_ptx(operation)?;
        if is_projection_family(operation) {
            validate_projection_ptx(bytes)?;
        }
        let mut module = std::ptr::null_mut();
        // SAFETY: current owned context, writable module out pointer, and
        // static trusted NUL-terminated PTX remains live indefinitely.
        check("cuModuleLoadData", unsafe {
            (self.load_module)(&mut module, crate::arch_ptx::image(bytes).as_ptr().cast())
        })?;
        if module.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleLoadData"));
        }
        Ok(ModuleHandle(module as usize))
    }
    pub(crate) fn fixed_function(&self, module: ModuleHandle, operation: FixedOperation) -> Result<FunctionHandle> {
        let mut function = std::ptr::null_mut();
        let entry = fixed_entry(operation)?;
        // SAFETY: live private module in current owner context; fixed C
        // entry name; valid writable opaque function output.
        check("cuModuleGetFunction", unsafe {
            (self.get_function)(&mut function, module.0 as *mut c_void, entry.as_ptr())
        })?;
        if function.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
        }
        Ok(FunctionHandle(function as usize))
    }
}
