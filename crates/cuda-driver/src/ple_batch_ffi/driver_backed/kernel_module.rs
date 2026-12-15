//! Closing of the cuBLAS wrapper, and the KernelModule that loads a PTX image and launches its entries (plain, dynamic
//! shared memory, cluster), reports the device geometry, and closes.

#[cfg(test)]
use super::ClusterShape;
use super::{
    BatchArg, Blas, CStr, Destroy, Error, FuncSetAttribute, KernelArguments, KernelModule, Launch, Library,
    LinearLaunch, ModuleFunction, ModuleLoad, Result, c_int, c_void, check, combine,
};
#[cfg(test)]
use crate::launch_ex::{LaunchAttribute, LaunchConfig, LaunchEx};

impl Blas {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        if let Some(h) = self.handle.take() {
            // SAFETY: actual handle after drain or constructor partial admission.
            result = check("cublasDestroy_v2", unsafe { (self.destroy)(h as *mut c_void) });
        }
        if let Some(s) = self.stream.take() {
            crate::compute_drain::unregister(s);
            // SAFETY: actual created stream, no undisclosed outstanding commands.
            result = combine(result, check("cuStreamDestroy_v2", unsafe { (self.stream_destroy)(s as *mut c_void) }));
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
        owner.functions.try_reserve_exact(entries.len()).map_err(|_| Error::HostAllocation)?;
        let result = owner.init_functions(ptx, entries, (load, function));
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    /// Loads the module image and resolves every entry; the module and functions stay recorded for `close`.
    fn init_functions(
        &mut self,
        ptx: &'static [u8],
        entries: &'static [&'static CStr],
        (load, function): (ModuleLoad, ModuleFunction),
    ) -> Result<()> {
        let mut m = std::ptr::null_mut(); // SAFETY: actual immutable pinned NUL PTX.
        check("cuModuleLoadData", unsafe { load(&mut m, crate::arch_ptx::image(ptx).as_ptr().cast()) })?;
        if m.is_null() {
            return Err(Error::InvalidDriverValue("cuModuleLoadData"));
        }
        self.module = Some(m as usize);
        for entry in entries {
            let mut f = std::ptr::null_mut(); // SAFETY: real module, static declared symbol.
            check("cuModuleGetFunction", unsafe { function(&mut f, m, entry.as_ptr()) })?;
            if f.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            self.functions.push(f as usize);
        }
        Ok(())
    }
    pub(crate) fn launch(&self, index: usize, launch: LinearLaunch, args: &mut KernelArguments) -> Result<()> {
        self.launch_dynamic(index, launch, 0, args)
    }
    /// `launch` with `smem` bytes of dynamic shared memory. Above the 48 KiB default the function is first opted in
    /// with `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` (the device's opt-in limit is the caller's check).
    pub(crate) fn launch_dynamic(
        &self,
        index: usize,
        launch: LinearLaunch,
        smem: u32,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let LinearLaunch { grid, block, stream } = launch;
        if grid == 0 || !matches!(block, 128 | 256 | 512 | 1024) || stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let function = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
        if smem > 48 * 1024 {
            self.allow_dynamic_shared(function, smem)?;
        }
        args.pack()?;
        // SAFETY: owned boxed command fields and exact producer-declared
        // ABI persist until drain; Driver copies the parameter pointer array
        // during this call. No pointer/entry escapes to public callers.
        let (function, stream, pointers) = (function as *mut c_void, stream as *mut c_void, args.pointers.as_mut_ptr());
        check("cuLaunchKernel", unsafe {
            (self.launch)(function, grid, 1, 1, block, 1, 1, smem, stream, pointers, std::ptr::null_mut())
        })
    }
    /// `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)` of one function of this module.
    fn allow_dynamic_shared(&self, function: usize, smem: u32) -> Result<()> {
        let library = self._library.as_ref().ok_or(Error::LibraryUnavailable)?;
        let set_attribute = symbol!(library, c"cuFuncSetAttribute", FuncSetAttribute);
        let attribute = crate::launch_ex::FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED;
        // SAFETY: the function belongs to this live module and the context is current (the launch contract).
        check("cuFuncSetAttribute", unsafe { set_attribute(function as *mut c_void, attribute, smem as c_int) })
    }
    /// Compute capability, multiprocessor count and opt-in shared memory of the device that is current (the caller runs
    /// inside `Context::enter`).
    pub(crate) fn device_geometry(&self) -> Result<crate::ple_batch_ffi::DeviceGeometry> {
        type CtxGetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
        type DeviceAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
        let library = self._library.as_ref().ok_or(Error::LibraryUnavailable)?;
        let device = symbol!(library, c"cuCtxGetDevice", CtxGetDevice);
        let attribute = symbol!(library, c"cuDeviceGetAttribute", DeviceAttribute);
        let mut d: c_int = 0;
        // SAFETY: a valid out-pointer to a live local; a current context is the caller's precondition.
        check("cuCtxGetDevice", unsafe { device(&mut d) })?;
        let read = |id: c_int, what: &'static str| -> Result<u32> {
            let mut value: c_int = 0;
            // SAFETY: valid out-pointer to a live local and the device just returned by the driver.
            check(what, unsafe { attribute(&mut value, id, d) })?;
            u32::try_from(value).map_err(|_| Error::InvalidDriverValue(what))
        };
        Ok(crate::ple_batch_ffi::DeviceGeometry {
            cc_major: read(75, "cuDeviceGetAttribute(compute capability major)")?,
            multiprocessors: read(16, "cuDeviceGetAttribute(multiprocessors)")?,
            shared_optin: read(97, "cuDeviceGetAttribute(shared memory opt-in)")?,
        })
    }
    /// `cuLaunchKernelEx` with a thread-block cluster (sm_90+): grid `[x, y, 1]`, `block` threads, cluster `[cx, 1,
    /// 1]`,
    /// `smem` bytes of dynamic shared memory (opted in first with `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`).
    /// Row 2.5 (`qsa_cluster.cu`). Capturable into a graph like any launch.
    #[cfg(test)]
    pub(crate) fn launch_cluster(
        &self,
        index: usize,
        shape: ClusterShape,
        stream: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let ClusterShape { grid, block, cluster_x, smem } = shape;
        if !cluster_launch_admitted(grid, block, cluster_x, stream) {
            return Err(Error::InvalidQwenShape);
        }
        let function = *self.functions.get(index).ok_or(Error::UnsupportedQwenOperation)?;
        let library = self._library.as_ref().ok_or(Error::LibraryUnavailable)?;
        let launch_ex = symbol!(library, c"cuLaunchKernelEx", LaunchEx);
        let set_attribute = symbol!(library, c"cuFuncSetAttribute", FuncSetAttribute);
        args.pack()?;
        check("cuFuncSetAttribute", unsafe {
            set_attribute(function as *mut c_void, crate::launch_ex::FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED, smem as c_int)
        })?;
        launch_cluster_kernel(launch_ex, function, (shape, stream), args)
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

/// A cluster launch needs a non-empty grid whose x extent the cluster width divides, 1..=1024 threads and a stream.
#[cfg(test)]
fn cluster_launch_admitted(grid: [u32; 2], block: u32, cluster_x: u32, stream: usize) -> bool {
    !(grid[0] == 0
        || grid[1] == 0
        || block == 0
        || block > 1024
        || cluster_x == 0
        || !grid[0].is_multiple_of(cluster_x)
        || stream == 0)
}

#[cfg(test)]
fn launch_cluster_kernel(
    launch_ex: LaunchEx,
    function: usize,
    (shape, stream): (ClusterShape, usize),
    args: &mut KernelArguments,
) -> Result<()> {
    let mut attribute = LaunchAttribute::cluster_x(shape.cluster_x);
    let config = LaunchConfig {
        grid: [shape.grid[0], shape.grid[1], 1],
        block: [shape.block, 1, 1],
        smem: shape.smem,
        stream: stream as *mut c_void,
        attrs: &mut attribute,
        num_attrs: 1,
    };
    // SAFETY: owned argument storage persists until the stream drains (the driver copies the parameters during
    // the call); the config and the attribute live across the call; the function belongs to this module.
    check("cuLaunchKernelEx", unsafe {
        launch_ex(&config, function as *mut c_void, args.pointers.as_mut_ptr(), std::ptr::null_mut())
    })
}

impl KernelArguments {
    /// Points `pointers` at every value in order; addresses are copied into plain `u64` slots first.
    fn pack(&mut self) -> Result<()> {
        self.pointers.clear();
        self.pointers.try_reserve_exact(self.values.len()).map_err(|_| Error::HostAllocation)?;
        self.addresses.clear();
        self.addresses.try_reserve_exact(self.values.len()).map_err(|_| Error::HostAllocation)?;
        self.addresses.resize(self.values.len(), 0);
        for (index, arg) in self.values.iter_mut().enumerate() {
            self.pointers.push(match arg {
                BatchArg::Address(x) => {
                    // CUDA consumes an actual uint64_t parameter, never
                    // the unspecified Rust representation of BufferHandle.
                    self.addresses[index] = x.qwen_address();
                    (&mut self.addresses[index] as *mut u64).cast()
                }
                BatchArg::NullAddress => (&mut self.null as *mut u64).cast(),
                BatchArg::I32(x) => (x as *mut i32).cast(),
                BatchArg::I64(x) => (x as *mut i64).cast(),
                BatchArg::U32(x) => (x as *mut u32).cast(),
                BatchArg::F32(x) => (x as *mut f32).cast(),
            });
        }
        Ok(())
    }
}
