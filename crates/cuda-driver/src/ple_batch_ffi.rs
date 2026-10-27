//! Optional private original-prefill ABI, shared only by closed whole-owner producers.
//! CUDA12.x/cuBLAS12 GemmEx constants mirror imported prefill/gemm.cu.
use crate::{Error, Result, combine, ffi::BufferHandle};
use std::ffi::CStr;

pub(crate) enum BatchArg {
    Address(BufferHandle),
    NullAddress,
    I32(i32),
    I64(i64),
    U32(u32),
    F32(f32),
}
pub(crate) struct KernelArguments {
    values: Box<[BatchArg]>,
    null: u64,
    pointers: Vec<*mut std::ffi::c_void>,
    addresses: Vec<u64>,
}
impl KernelArguments {
    pub(crate) fn new(values: Vec<BatchArg>) -> Self {
        Self {
            values: values.into_boxed_slice(),
            null: 0,
            pointers: Vec::new(),
            addresses: Vec::new(),
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) enum InputType {
    Bf16,
    F16,
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
    use libc::{c_int, c_uint, c_void};
    type Create = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type SetStream = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type SetWorkspace = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
    type SetMath = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type Gemm = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;
    type StreamCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
    type ModuleLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
    type ModuleFunction =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> c_int;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    use crate::launch_ex::{FuncSetAttribute, LaunchAttribute, LaunchConfig, LaunchEx};
    struct Library(*mut c_void);
    impl Library {
        fn open(name: &'static CStr) -> Result<Self> {
            // SAFETY: fixed private library name, owned dlopen reference.
            let ptr = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if ptr.is_null() {
                Err(Error::LibraryUnavailable)
            } else {
                Ok(Self(ptr))
            }
        }
    }
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: actual owned dlopen handle.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
    macro_rules! symbol {
        ($l:ident,$name:literal,$ty:ty) => {{
            // SAFETY: private fixed symbol/signature; not a caller resolver.
            let p = unsafe { libc::dlsym($l.0, $name.as_ptr()) };
            if p.is_null() {
                return Err(Error::MissingSymbol(
                    $name.to_str().expect("static ASCII ABI"),
                ));
            }
            // SAFETY: exact Linux64 ABI paired with the static name above.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    fn check(op: &'static str, code: c_int) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: op,
                code,
            })
        }
    }
    pub(crate) struct Blas {
        _driver: Option<Library>,
        _vendor: Option<Library>,
        handle: Option<usize>,
        stream: Option<usize>,
        destroy: Destroy,
        stream_destroy: Destroy,
        sync: Destroy,
        gemm: Gemm,
    }
    impl Blas {
        pub(crate) fn load(workspace: BufferHandle, bytes: usize) -> Result<Self> {
            if bytes != 32 * 1024 * 1024 {
                return Err(Error::InvalidSize);
            }
            workspace.validate_projection_extent(bytes, 256)?;
            let driver = Library::open(c"libcuda.so.1")?;
            let vendor = Library::open(c"libcublas.so.12")?;
            let create = symbol!(vendor, c"cublasCreate_v2", Create);
            let set_stream = symbol!(vendor, c"cublasSetStream_v2", SetStream);
            let set_workspace = symbol!(vendor, c"cublasSetWorkspace_v2", SetWorkspace);
            let set_math = symbol!(vendor, c"cublasSetMathMode", SetMath);
            let stream_create = symbol!(driver, c"cuStreamCreate", StreamCreate);
            let mut owner = Self {
                destroy: symbol!(vendor, c"cublasDestroy_v2", Destroy),
                stream_destroy: symbol!(driver, c"cuStreamDestroy_v2", Destroy),
                sync: symbol!(driver, c"cuStreamSynchronize", Destroy),
                gemm: symbol!(vendor, c"cublasGemmEx", Gemm),
                handle: None,
                stream: None,
                _driver: Some(driver),
                _vendor: Some(vendor),
            };
            let result = (|| {
                let mut stream = std::ptr::null_mut();
                // SAFETY: current owner Context; actual private NON_BLOCKING stream.
                check("cuStreamCreate", unsafe { stream_create(&mut stream, 1) })?;
                if stream.is_null() {
                    return Err(Error::InvalidDriverValue("cuStreamCreate"));
                }
                owner.stream = Some(stream as usize);
                crate::compute_drain::register(stream as usize);
                let mut h = std::ptr::null_mut();
                // SAFETY: current owner Context, valid writable output.
                check("cublasCreate_v2", unsafe { create(&mut h) })?;
                if h.is_null() {
                    return Err(Error::InvalidDriverValue("cublasCreate_v2"));
                }
                owner.handle = Some(h as usize);
                // SAFETY: actual owned handle/stream and admitted whole workspace.
                check("cublasSetStream_v2", unsafe { set_stream(h, stream) })?;
                check("cublasSetWorkspace_v2", unsafe {
                    set_workspace(h, workspace.qwen_address() as *mut c_void, bytes)
                })?;
                check("cublasSetMathMode", unsafe { set_math(h, 0) })?; // CUBLAS_DEFAULT_MATH
                Ok(())
            })();
            if let Err(e) = result {
                return combine(Err(e), owner.close());
            }
            Ok(owner)
        }
        pub(crate) fn stream(&self) -> usize {
            self.stream.expect("private live stream")
        }
        #[allow(clippy::too_many_arguments)]
        fn gemm(
            &self,
            kind: InputType,
            x: BufferHandle,
            w: BufferHandle,
            y: BufferHandle,
            t: i32,
            n: i32,
            k: i32,
            alpha: &f32,
            beta: &f32,
        ) -> Result<()> {
            if !(1..=8192).contains(&t)
                || !matches!(
                    (n, k),
                    (10240, 2560)
                        | (2560, 2560)
                        | (320, 10240)
                        | (10240, 320)
                        | (4, 10240)
                        | (6144, 2560)
                        | (2560, 6144)
                        | (48, 2560)
                        | (12288, 2560)
                        | (512, 2560)
                        | (128, 2560)
                        // Literal Original shared expert and shared-router
                        // shapes; private typed producers authenticate owners.
                        | (640, 2560)
                        | (2560, 640)
                        | (1, 2560)
                )
                || *alpha != 1.0
                || (*beta != 0.0 && *beta != 1.0)
            {
                return Err(Error::InvalidQwenShape);
            }
            x.validate_projection_extent(t as usize * k as usize * 2, 2)?;
            w.validate_projection_extent(n as usize * k as usize * 2, 2)?;
            y.validate_projection_extent(t as usize * n as usize * 4, 4)?;
            let dtype = match kind {
                InputType::Bf16 => 14,
                InputType::F16 => 2,
            }; // CUDA_R_16BF/F
            // SAFETY: only closed producers call this private ABI after whole
            // owner Context/shape/alias checks. Actual owners and alpha/beta
            // command storage remain live through the same stream drain.
            check("cublasGemmEx", unsafe {
                (self.gemm)(
                    self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                    1,
                    0,
                    n,
                    t,
                    k,
                    (alpha as *const f32).cast(),
                    w.qwen_address() as *const c_void,
                    dtype,
                    k,
                    x.qwen_address() as *const c_void,
                    dtype,
                    k,
                    (beta as *const f32).cast(),
                    y.qwen_address() as *mut c_void,
                    0,
                    n,
                    68,
                    -1,
                )
            }) // OP_T/OP_N/F32/COMPUTE32F/DEFAULT
        }
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn gemm_bf16(
            &self,
            x: BufferHandle,
            w: BufferHandle,
            y: BufferHandle,
            t: i32,
            n: i32,
            k: i32,
            alpha: &f32,
            beta: &f32,
        ) -> Result<()> {
            self.gemm(InputType::Bf16, x, w, y, t, n, k, alpha, beta)
        }
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn gemm_f16(
            &self,
            x: BufferHandle,
            w: BufferHandle,
            y: BufferHandle,
            t: i32,
            n: i32,
            k: i32,
            alpha: &f32,
            beta: &f32,
        ) -> Result<()> {
            self.gemm(InputType::F16, x, w, y, t, n, k, alpha, beta)
        }
        // Only the original interleaved Alpha/Beta whole bank, N48/K2560/ldy96.
        // Caller authenticates the actual whole bank and derives no public span.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn gemm_bf16_interleaved_ab(
            &self,
            x: BufferHandle,
            w: BufferHandle,
            ab: BufferHandle,
            t: i32,
            beta_role: bool,
            alpha: &f32,
            beta: &f32,
        ) -> Result<()> {
            if !(1..=8192).contains(&t) || *alpha != 1.0 || (*beta != 0.0 && *beta != 1.0) {
                return Err(Error::InvalidQwenShape);
            }
            x.validate_projection_extent(t as usize * 2560 * 2, 2)?;
            w.validate_projection_extent(48 * 2560 * 2, 2)?;
            let whole = t as usize * 96 * 4;
            ab.validate_projection_extent(whole, 4)?;
            let offset = if beta_role { 48 * 4 } else { 0 };
            let bytes = ((t as usize - 1) * 96 + 48) * 4;
            let y = ab.checked_subspan(whole, offset, bytes)?;
            // SAFETY: fixed exact originalABstride; actual owners retained by
            // the GDN producer until same-stream drain. No arbitrary ldy API.
            check("cublasGemmEx", unsafe {
                (self.gemm)(
                    self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                    1,
                    0,
                    48,
                    t,
                    2560,
                    (alpha as *const f32).cast(),
                    w.qwen_address() as *const c_void,
                    14,
                    2560,
                    x.qwen_address() as *const c_void,
                    14,
                    2560,
                    (beta as *const f32).cast(),
                    y.qwen_address() as *mut c_void,
                    0,
                    96,
                    68,
                    -1,
                )
            })
        }
        /// Closed Original Option-B layouts. WHOLE owner checks are made by
        /// NativeGdnGemm before these private admitted addresses reach cuBLAS.
        /// F16 admits QKV/Z/Out and Original shared expert; BF16 admits
        /// interleaved Alpha/Beta and the Original router/shared scalar.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn gemm_gdn(
            &self, bf16: bool, x: BufferHandle, w: BufferHandle, y: BufferHandle,
            t: i32, n: i32, k: i32, ldy: i32, y_offset: usize, beta: &f32,
        ) -> Result<()> {
            if !(1..=8192).contains(&t) { return Err(Error::InvalidQwenShape); }
            if bf16 {
                let interleaved=(n,k,ldy)==(48,2560,96)&&matches!(y_offset,0|48);
                let moe=matches!((n,k),(512,2560)|(1,2560))&&ldy==n&&y_offset==0;
                if (!interleaved&&!moe)||(*beta!=0.0&&*beta!=1.0) {return Err(Error::InvalidQwenShape);}
            } else if !matches!((n,k),(10240,2560)|(6144,2560)|(2560,6144)|(640,2560)|(2560,640))
                || ldy!=n || y_offset!=0 || *beta!=0.0 { return Err(Error::InvalidQwenShape); }
            x.validate_projection_extent(t as usize*k as usize*2,2)?;
            w.validate_projection_extent(n as usize*k as usize*2,2)?;
            let whole=t as usize*ldy as usize*4;
            y.validate_projection_extent(whole,4)?;
            let consumed=((t as usize-1)*ldy as usize+n as usize)*4;
            let output=y.checked_subspan(whole,y_offset*4,consumed)?;
            let dtype=if bf16 {14} else {2};
            let alpha=1.0f32;
            // SAFETY: fixed shapes/stride/offset from authentic WHOLE loans.
            // The exclusive actual workspace and producer-owned arguments,
            // buffers and weights are retained through its same-stream drain.
            // Default cuBLAS HOST scalar mode consumes alpha/beta in this call.
            check("cublasGemmEx",unsafe{(self.gemm)(
                self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                1,0,n,t,k,(&alpha as *const f32).cast(),
                w.qwen_address() as *const c_void,dtype,k,
                x.qwen_address() as *const c_void,dtype,k,
                (beta as *const f32).cast(),output.qwen_address() as *mut c_void,
                0,ldy,68,-1,
            )})
        }
        pub(crate) fn synchronize(&self) -> Result<()> {
            // SAFETY: actual private stream remains owned through this call.
            crate::compute_drain::timed(7, || check("cuStreamSynchronize", unsafe {
                (self.sync)(self.stream() as *mut c_void)
            }))
        }
        pub(crate) fn close(mut self) -> Result<()> {
            self.close_inner()
        }
        fn close_inner(&mut self) -> Result<()> {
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

    pub(crate) struct KernelModule {
        _library: Option<Library>,
        module: Option<usize>,
        functions: Vec<usize>,
        launch: Launch,
        unload: Destroy,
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
        fn close_inner(&mut self) -> Result<()> {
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
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::{Blas, KernelModule};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct Blas;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Blas {
    pub(crate) fn load(_: BufferHandle, _: usize) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream(&self) -> usize {
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: i32,
        _: i32,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_f16(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: i32,
        _: i32,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16_interleaved_ab(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: BufferHandle,
        _: i32,
        _: bool,
        _: &f32,
        _: &f32,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_gdn(
        &self, _: bool, _: BufferHandle, _: BufferHandle, _: BufferHandle,
        _: i32, _: i32, _: i32, _: i32, _: usize, _: &f32,
    ) -> Result<()> { Err(Error::UnsupportedPlatform) }
    pub(crate) fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct KernelModule;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl KernelModule {
    pub(crate) fn load(_: &'static [u8], _: &'static [&'static CStr]) -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        _: usize,
        _: u32,
        _: u32,
        _: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let _ = (&args.values, &args.null, &args.pointers, &args.addresses);
        Err(Error::UnsupportedPlatform)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_cluster(&self, _: usize, _: [u32; 2], _: u32, _: u32, _: u32, _: usize, _: &mut KernelArguments) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(self) -> Result<()> {
        Ok(())
    }
}
