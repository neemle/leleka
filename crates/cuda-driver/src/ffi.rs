//! Private audited C ABI boundary. No host or device pointers are exported.
//! Behavior references: CUDA Driver API archive 13.0.1 context management,
//! memory management, and api-sync-behavior.html. Exact create/pointer ABI was
//! checked against the official pinned CUDA 13.0.88 cuda.h (line 25633 declares
//! cuCtxCreate_v2 with THREE arguments; line 90 maps today's cuCtxCreate alias
//! to cuCtxCreate_v4; line 274 defines the 64-bit CUdeviceptr). This header is
//! verification evidence only and is not a production dependency. Do not infer
//! a fixed export ABI from the newer alias.

use crate::{Error, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextHandle(usize);
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferHandle(u64);

#[derive(Clone, Copy)]
pub(crate) struct ModuleHandle(usize);
#[derive(Clone, Copy)]
pub(crate) struct FunctionHandle(usize);

struct ArgumentStorage {
    addresses: [u64; 3],
    count: u32,
    parameters: [*mut std::ffi::c_void; 4],
}
// Convert the allocation to raw ownership BEFORE forming field pointers.
// A later move or mutable borrow of a Box must not retag/invalidate pointers
// derived from it (std::boxed unsafe-code considerations). This owner moves
// only a NonNull value; it never creates a reference to the pointed-to storage.
// Drop reconstructs the Box once, after completion or before any launch attempt.
pub(crate) struct LaunchArguments {
    storage: std::ptr::NonNull<ArgumentStorage>,
}
impl LaunchArguments {
    pub(crate) fn new(a: BufferHandle, b: BufferHandle, output: BufferHandle, count: u32) -> Self {
        let storage = Box::into_raw(Box::new(ArgumentStorage {
            addresses: [a.0, b.0, output.0],
            count,
            parameters: [std::ptr::null_mut(); 4],
        }));
        // SAFETY: the non-null allocation is now uniquely raw-owned and stable.
        // Initialize all self-referential pointers without borrowing/moving a
        // Box or creating new references to the entire allocation.
        unsafe {
            for i in 0..3 {
                (*storage).parameters[i] = (&raw mut (*storage).addresses[i]).cast();
            }
            (*storage).parameters[3] = (&raw mut (*storage).count).cast();
        }
        Self {
            storage: std::ptr::NonNull::new(storage).expect("Box allocation is non-null"),
        }
    }
}
impl Drop for LaunchArguments {
    fn drop(&mut self) {
        // SAFETY: exactly one owner reconstructs this Box. The caller only
        // permits Drop before a launch or after successful synchronization;
        // ambiguous completion forgets this owner and retains the allocation.
        unsafe {
            drop(Box::from_raw(self.storage.as_ptr()));
        }
    }
}

#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
    use libc::{c_int, c_uint, c_void};

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuDevicePtr = u64;
    type Init = unsafe extern "C" fn(c_uint) -> CuResult;
    type DriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CuResult;
    type DeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type ContextCreateV2 = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
    type ContextDestroyV2 = unsafe extern "C" fn(CuContext) -> CuResult;
    type ContextPushCurrentV2 = unsafe extern "C" fn(CuContext) -> CuResult;
    type ContextPopCurrentV2 = unsafe extern "C" fn(*mut CuContext) -> CuResult;
    type ContextSynchronize = unsafe extern "C" fn() -> CuResult;
    type MemAllocV2 = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type MemFreeV2 = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type MemcpyHtoDV2 = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type ModuleLoadData = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CuResult;
    type ModuleGetFunction =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> CuResult;
    type ModuleUnload = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type LaunchKernel = unsafe extern "C" fn(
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
    ) -> CuResult;
    static FIXED_PTX: &[u8] = concat!(include_str!("vector_add.ptx"), "\0").as_bytes();
    type MemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;

    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: this is the successful dlopen handle, owned exactly once.
            // All loaded functions live in Api alongside this Library. Driver
            // owner borrows retain Api through all resource operations/cleanup.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }

    pub(crate) struct Api {
        _library: Library,
        init: Init,
        version: DriverGetVersion,
        device: DeviceGet,
        create: ContextCreateV2,
        destroy: ContextDestroyV2,
        push: ContextPushCurrentV2,
        pop: ContextPopCurrentV2,
        synchronize: ContextSynchronize,
        allocate: MemAllocV2,
        free: MemFreeV2,
        copy_from: MemcpyHtoDV2,
        copy_to: MemcpyDtoHV2,
        load_module: ModuleLoadData,
        get_function: ModuleGetFunction,
        unload_module: ModuleUnload,
        launch_kernel: LaunchKernel,
    }
    fn check(operation: &'static str, code: CuResult) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver { operation, code })
        }
    }
    impl Api {
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: a fixed NUL-terminated soname, no caller-provided paths;
            // immediate local symbol resolution, with null checked before use.
            let handle = unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            };
            if handle.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let library = Library(handle);
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {{
                    // SAFETY: valid owned library handle and static C name.
                    let address = unsafe { libc::dlsym(library.0, $name.as_ptr()) };
                    if address.is_null() {
                        return Err(Error::MissingSymbol(
                            $name.to_str().expect("static ASCII symbol"),
                        ));
                    }
                    // SAFETY: the fixed ABI name is paired with its exact
                    // documented signature. Linux64 supports dlsym function
                    // addresses; no generic or caller-selected reinterpretation.
                    unsafe { std::mem::transmute::<*mut c_void, $ty>(address) }
                }};
            }
            let init = symbol!(c"cuInit", Init);
            let version = symbol!(c"cuDriverGetVersion", DriverGetVersion);
            let device = symbol!(c"cuDeviceGet", DeviceGet);
            let create = symbol!(c"cuCtxCreate_v2", ContextCreateV2);
            let destroy = symbol!(c"cuCtxDestroy_v2", ContextDestroyV2);
            let push = symbol!(c"cuCtxPushCurrent_v2", ContextPushCurrentV2);
            let pop = symbol!(c"cuCtxPopCurrent_v2", ContextPopCurrentV2);
            let synchronize = symbol!(c"cuCtxSynchronize", ContextSynchronize);
            let allocate = symbol!(c"cuMemAlloc_v2", MemAllocV2);
            let free = symbol!(c"cuMemFree_v2", MemFreeV2);
            let copy_from = symbol!(c"cuMemcpyHtoD_v2", MemcpyHtoDV2);
            let copy_to = symbol!(c"cuMemcpyDtoH_v2", MemcpyDtoHV2);
            let load_module = symbol!(c"cuModuleLoadData", ModuleLoadData);
            let get_function = symbol!(c"cuModuleGetFunction", ModuleGetFunction);
            let unload_module = symbol!(c"cuModuleUnload", ModuleUnload);
            let launch_kernel = symbol!(c"cuLaunchKernel", LaunchKernel);
            Ok(Self {
                _library: library,
                init,
                version,
                device,
                create,
                destroy,
                push,
                pop,
                synchronize,
                allocate,
                free,
                copy_from,
                copy_to,
                load_module,
                get_function,
                unload_module,
                launch_kernel,
            })
        }
        pub(crate) fn load_fixed_module(&self) -> Result<ModuleHandle> {
            let mut module = std::ptr::null_mut();
            // SAFETY: current owned context, writable module out pointer, and
            // static trusted NUL-terminated PTX remains live indefinitely.
            check("cuModuleLoadData", unsafe {
                (self.load_module)(&mut module, FIXED_PTX.as_ptr().cast())
            })?;
            if module.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleLoadData"));
            }
            Ok(ModuleHandle(module as usize))
        }
        pub(crate) fn fixed_function(&self, module: ModuleHandle) -> Result<FunctionHandle> {
            let mut function = std::ptr::null_mut();
            // SAFETY: live private module in current owner context; fixed C
            // entry name; valid writable opaque function output.
            check("cuModuleGetFunction", unsafe {
                (self.get_function)(
                    &mut function,
                    module.0 as *mut c_void,
                    c"leleka_vector_add_f32".as_ptr(),
                )
            })?;
            if function.is_null() {
                return Err(Error::InvalidDriverValue("cuModuleGetFunction"));
            }
            Ok(FunctionHandle(function as usize))
        }
        pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
            // SAFETY: usable handle was consumed before this single attempt,
            // current context owns it, and all prior work completed. It is
            // never retried or reused even when unload reports failure.
            check("cuModuleUnload", unsafe {
                (self.unload_module)(module.0 as *mut c_void)
            })
        }
        pub(crate) fn launch(
            &self,
            function: FunctionHandle,
            grid: u32,
            arguments: &mut LaunchArguments,
        ) -> Result<()> {
            // SAFETY: fixed live function/owner context; checked exact shapes,
            // nonaliasing output and grid; six fixed dimensions + sharedBytes;
            // null stream/extra. Four pointer entries address initialized typed
            // boxed values, NOT device addresses interpreted as host pointers.
            // Caller keeps the entire box/table alive through mandatory sync,
            // and retains it permanently on ambiguous completion.
            check("cuLaunchKernel", unsafe {
                (self.launch_kernel)(
                    function.0 as *mut c_void,
                    grid,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    (&raw mut (*arguments.storage.as_ptr()).parameters).cast(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn init(&self) -> Result<()> {
            // SAFETY: resolved exact ABI, mandated zero flags, live library.
            check("cuInit", unsafe { (self.init)(0) })
        }
        pub(crate) fn version(&self) -> Result<i32> {
            let mut value = 0;
            // SAFETY: resolved ABI and valid initialized writable C int.
            check("cuDriverGetVersion", unsafe { (self.version)(&mut value) })?;
            Ok(value)
        }
        pub(crate) fn device(&self, ordinal: i32) -> Result<i32> {
            let mut value = 0;
            // SAFETY: resolved ABI, valid out pointer, ordinal prevalidated.
            check("cuDeviceGet", unsafe { (self.device)(&mut value, ordinal) })?;
            Ok(value)
        }
        pub(crate) fn create(&self, device: i32) -> Result<ContextHandle> {
            let mut context = std::ptr::null_mut();
            // SAFETY: exact legacy v2 THREE-argument ABI, zero flags, a device
            // returned by cuDeviceGet, and a valid writable context pointer.
            check("cuCtxCreate_v2", unsafe {
                (self.create)(&mut context, 0, device)
            })?;
            if context.is_null() {
                return Err(Error::InvalidDriverValue("cuCtxCreate_v2"));
            }
            Ok(ContextHandle(context as usize))
        }
        pub(crate) fn destroy(&self, context: ContextHandle) -> Result<()> {
            // SAFETY: this handle was created by this Api and remains owned by
            // the caller context. No buffer can outlive the borrow owner. This
            // API explicitly supports destroying a non-current owned context.
            check("cuCtxDestroy_v2", unsafe {
                (self.destroy)(context.0 as CuContext)
            })
        }
        pub(crate) fn push(&self, context: ContextHandle) -> Result<()> {
            // SAFETY: live private context, same creating thread (Rc owners).
            check("cuCtxPushCurrent_v2", unsafe {
                (self.push)(context.0 as CuContext)
            })
        }
        pub(crate) fn pop(&self) -> Result<ContextHandle> {
            let mut context = std::ptr::null_mut();
            // SAFETY: called after successful create/push on the same thread,
            // valid out pointer. Callers verify identity and poison on failure.
            check("cuCtxPopCurrent_v2", unsafe { (self.pop)(&mut context) })?;
            Ok(ContextHandle(context as usize))
        }
        pub(crate) fn synchronize(&self) -> Result<()> {
            // SAFETY: caller guard makes its live owned context current.
            check("cuCtxSynchronize", unsafe { (self.synchronize)() })
        }
        pub(crate) fn allocate(&self, bytes: usize) -> Result<BufferHandle> {
            let mut ptr = 0;
            // SAFETY: current-context guard; nonzero, bounded size validated
            // before mutation; valid u64 CUdeviceptr output on Linux64.
            check("cuMemAlloc_v2", unsafe { (self.allocate)(&mut ptr, bytes) })?;
            if ptr == 0 {
                return Err(Error::InvalidDriverValue("cuMemAlloc_v2"));
            }
            Ok(BufferHandle(ptr))
        }
        pub(crate) fn free(&self, buffer: BufferHandle) -> Result<()> {
            // SAFETY: uniquely owned allocation, owner context is current.
            // Poisoned/uncertain contexts never enter this operation.
            check("cuMemFree_v2", unsafe { (self.free)(buffer.0) })
        }
        pub(crate) fn copy_from(&self, buffer: BufferHandle, owned: &[u8]) -> Result<()> {
            // SAFETY: buffer owner is current, exact allocation size checked,
            // and the caller owns this staging allocation. It synchronizes on
            // both success/error and leaks staging on ambiguous completion, so
            // the pointer stays valid even if the call retains it after return.
            check("cuMemcpyHtoD_v2", unsafe {
                (self.copy_from)(buffer.0, owned.as_ptr().cast(), owned.len())
            })
        }
        pub(crate) fn copy_to(&self, buffer: BufferHandle, owned: &mut [u8]) -> Result<()> {
            // SAFETY: valid owned writable staging of exactly the allocation
            // size; current owner context; caller synchronizes or leaks as
            // above. No borrowed output is passed directly to the driver.
            check("cuMemcpyDtoH_v2", unsafe {
                (self.copy_to)(owned.as_mut_ptr().cast(), buffer.0, owned.len())
            })
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use enabled::Api;

#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn load() -> Result<Self> {
        if cfg!(feature = "cuda-driver") {
            Err(Error::UnsupportedPlatform)
        } else {
            Err(Error::Disabled)
        }
    }
    pub(crate) fn load_fixed_module(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fixed_function(&self, module: ModuleHandle) -> Result<FunctionHandle> {
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut LaunchArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    // These methods cannot be reached through the safe API: load always fails.
    pub(crate) fn init(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn version(&self) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn device(&self, _: i32) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn create(&self, _: i32) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn push(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn pop(&self) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn allocate(&self, _: usize) -> Result<BufferHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn free(&self, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_from(&self, _: BufferHandle, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_to(&self, _: BufferHandle, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
