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
#[derive(Clone, Copy)]
#[cfg_attr(
    not(all(
        feature = "cuda-driver",
        target_os = "linux",
        target_pointer_width = "64"
    )),
    expect(
        dead_code,
        reason = "No device handle is constructed on unavailable configurations"
    )
)]
pub(crate) struct BufferHandle(u64);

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
