//! Moved out of the parent module by STRA-338: impl Blas (2), impl Drop_for_Blas, impl KernelModule, impl Drop_for_KernelModule.

#[allow(unused_imports)]
use super::*;

impl Blas {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        if let Some(h) = self.handle.take() {
            // SAFETY: actual handle after drain or constructor partial admission.
            result = check("cublasDestroy_v2", unsafe {
                (self.destroy)(h as *mut c_void)
            });
        }
        if let Some(s) = self.stream.take() {
            crate::compute_drain::unregister(s);
            // SAFETY: actual created stream, no undisclosed outstanding commands.
            result = combine(
                result,
                check("cuStreamDestroy_v2", unsafe {
                    (self.stream_destroy)(s as *mut c_void)
                }),
            );
        }
        if result.is_err() {
            // Unknown vendor cleanup retains its callable libraries.
            if let Some(driver) = self._driver.take() {
                std::mem::forget(driver);
            }
            if let Some(vendor) = self._vendor.take() {
                std::mem::forget(vendor);
            }
        }
        result
    }
}
impl Drop for Blas {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl KernelModule {
    pub(crate) fn load(ptx: &'static [u8], entries: &'static [&'static CStr]) -> Result<Self> {
        if ptx.last() != Some(&0) || entries.is_empty() || entries.len() > 32 {
            return Err(Error::InvalidQwenShape);
        }
        let library = Library::open(c"libcuda.so.1")?;
        let load = symbol!(library, c"cuModuleLoadData", ModuleLoad);
        let function = symbol!(library, c"cuModuleGetFunction", ModuleFunction);
        let mut owner = Self {
            launch: symbol!(library, c"cuLaunchKernel", Launch),
            unload: symbol!(library, c"cuModuleUnload", Destroy),
            _library: Some(library),
            module: None,
            functions: Vec::new(),
        };
        owner
            .functions
            .try_reserve_exact(entries.len())
            .map_err(|_| Error::HostAllocation)?;
        let result = (|| {
            let mut m = std::ptr::null_mut(); // SAFETY: actual immutable pinned NUL PTX.
            check("cuModuleLoadData", unsafe {
                load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast())
            })?;
            if m.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            owner.module = Some(m as usize);
            for entry in entries {
                let mut f = std::ptr::null_mut(); // SAFETY: real module, static declared symbol.
                check("cuModuleGetFunction", unsafe {
                    function(&mut f, m, entry.as_ptr())
                })?;
                if f.is_null() {
                    return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
                }
                owner.functions.push(f as usize);
            }
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub(crate) fn launch(
        &self,
        index: usize,
        grid: u32,
        block: u32,
        stream: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        if grid == 0 || !matches!(block, 128 | 256 | 512 | 1024) || stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let function = *self
            .functions
            .get(index)
            .ok_or(Error::UnsupportedQwenOperation)?;
        args.pointers.clear();
        args.pointers
            .try_reserve_exact(args.values.len())
            .map_err(|_| Error::HostAllocation)?;
        args.addresses.clear();
        args.addresses.try_reserve_exact(args.values.len())
            .map_err(|_| Error::HostAllocation)?;
        args.addresses.resize(args.values.len(), 0);
        for (index, arg) in args.values.iter_mut().enumerate() {
            args.pointers.push(match arg {
                BatchArg::Address(x) => {
                    // CUDA consumes an actual uint64_t parameter, never
                    // the unspecified Rust representation of BufferHandle.
                    args.addresses[index] = x.qwen_address();
                    (&mut args.addresses[index] as *mut u64).cast()
                },
                BatchArg::NullAddress => (&mut args.null as *mut u64).cast(),
                BatchArg::I32(x) => (x as *mut i32).cast(),
                BatchArg::I64(x) => (x as *mut i64).cast(),
                BatchArg::U32(x) => (x as *mut u32).cast(),
                BatchArg::F32(x) => (x as *mut f32).cast(),
            });
        }
        // SAFETY: owned boxed command fields and exact producer-declared
        // ABI persist until drain; Driver copies the parameter pointer array
        // during this call. No pointer/entry escapes to public callers.
        check("cuLaunchKernel", unsafe {
            (self.launch)(
                function as *mut c_void,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                stream as *mut c_void,
                args.pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        })
    }
    /// `cuLaunchKernelEx` with a thread-block cluster (sm_90+): grid `[x, y, 1]`, `block` threads, cluster `[cx, 1, 1]`,
    /// `smem` bytes of dynamic shared memory (opted in first with `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`).
    /// Row 2.5 (`qsa_cluster.cu`). Capturable into a graph like any launch.
    pub(crate) fn launch_cluster(
        &self,
        index: usize,
        grid: [u32; 2],
        block: u32,
        cluster_x: u32,
        smem: u32,
        stream: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        if grid[0] == 0 || grid[1] == 0 || block == 0 || block > 1024 || cluster_x == 0 || grid[0] % cluster_x != 0 || stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let function = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
        let library = self._library.as_ref().ok_or(Error::LibraryUnavailable)?;
        let launch_ex = symbol!(library, c"cuLaunchKernelEx", LaunchEx);
        let set_attribute = symbol!(library, c"cuFuncSetAttribute", FuncSetAttribute);
        args.pointers.clear();
        args.pointers.try_reserve_exact(args.values.len()).map_err(|_| Error::HostAllocation)?;
        args.addresses.clear();
        args.addresses.try_reserve_exact(args.values.len()).map_err(|_| Error::HostAllocation)?;
        args.addresses.resize(args.values.len(), 0);
        for (index, arg) in args.values.iter_mut().enumerate() {
            args.pointers.push(match arg {
                BatchArg::Address(x) => {
                    args.addresses[index] = x.qwen_address();
                    (&mut args.addresses[index] as *mut u64).cast()
                }
                BatchArg::NullAddress => (&mut args.null as *mut u64).cast(),
                BatchArg::I32(x) => (x as *mut i32).cast(),
                BatchArg::I64(x) => (x as *mut i64).cast(),
                BatchArg::U32(x) => (x as *mut u32).cast(),
                BatchArg::F32(x) => (x as *mut f32).cast(),
            });
        }
        check("cuFuncSetAttribute", unsafe {
            set_attribute(function as *mut c_void, crate::launch_ex::FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED, smem as c_int)
        })?;
        let mut attribute = LaunchAttribute::cluster_x(cluster_x);
        let config = LaunchConfig {
            grid: [grid[0], grid[1], 1],
            block: [block, 1, 1],
            smem,
            stream: stream as *mut c_void,
            attrs: &mut attribute,
            num_attrs: 1,
        };
        // SAFETY: owned argument storage persists until the stream drains (the driver copies the parameters during the call);
        // the config and the attribute live across the call; the function belongs to this module.
        check("cuLaunchKernelEx", unsafe {
            launch_ex(&config, function as *mut c_void, args.pointers.as_mut_ptr(), std::ptr::null_mut())
        })
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if let Some(m) = self.module.take() {
            // SAFETY: actual module after real queue drain.
            let result = check("cuModuleUnload", unsafe { (self.unload)(m as *mut c_void) });
            if result.is_err()
                && let Some(library) = self._library.take()
            {
                std::mem::forget(library);
            }
            result
        } else {
            Ok(())
        }
    }
}
impl Drop for KernelModule {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
