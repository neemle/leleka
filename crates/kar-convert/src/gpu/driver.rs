//! The few CUDA driver calls the encoder needs, loaded from the driver library at run time (no toolkit needed). The
//! only unsafe code of this crate.

use std::ffi::{CString, c_char, c_void};

#[cfg(windows)]
mod library {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub const NAME: &str = "nvcuda.dll";

    /// Null if the driver library is absent.
    pub fn open() -> *mut c_void {
        // SAFETY: a NUL-terminated name.
        unsafe { LoadLibraryA(c"nvcuda.dll".as_ptr()) }
    }

    /// Safety: `library` is an open handle and `name` is NUL-terminated.
    pub unsafe fn symbol(library: *mut c_void, name: *const c_char) -> *mut c_void {
        // SAFETY: the caller's contract.
        unsafe { GetProcAddress(library, name) }
    }
}

#[cfg(unix)]
mod library {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub const NAME: &str = "libcuda.so.1";

    /// Null if the driver library is absent. Flag 2 is RTLD_NOW.
    pub fn open() -> *mut c_void {
        // SAFETY: a NUL-terminated name.
        unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) }
    }

    /// Safety: `library` is an open handle and `name` is NUL-terminated.
    pub unsafe fn symbol(library: *mut c_void, name: *const c_char) -> *mut c_void {
        // SAFETY: the caller's contract.
        unsafe { dlsym(library, name) }
    }
}

pub type Handle = *mut c_void;

macro_rules! driver {
    ($($name:ident($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "system" fn($($arg),*) -> i32,)* }

        impl Api {
            fn load() -> Result<Self, String> {
                let library = library::open();
                if library.is_null() {
                    return Err(format!("{} is missing", library::NAME));
                }
                Ok(Self { $($name: {
                    // SAFETY: an open library and a NUL-terminated name.
                    let symbol = unsafe {
                        library::symbol(library, concat!(stringify!($name), "\0").as_ptr().cast())
                    };
                    if symbol.is_null() {
                        return Err(concat!("the driver lacks ", stringify!($name)).into());
                    }
                    // SAFETY: the name and the signature are those of the driver API.
                    unsafe { std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> i32>(symbol) }
                },)* })
            }
        }
    };
}

driver! {
    cuInit(u32);
    cuDeviceGet(*mut i32, i32);
    cuDeviceGetName(*mut c_char, i32, i32);
    cuDevicePrimaryCtxRetain(*mut Handle, i32);
    cuCtxSetCurrent(Handle);
    cuModuleLoadData(*mut Handle, *const u8);
    cuModuleGetFunction(*mut Handle, Handle, *const c_char);
    cuMemAlloc_v2(*mut u64, usize);
    cuMemFree_v2(u64);
    cuMemcpyHtoD_v2(u64, *const c_void, usize);
    cuMemcpyDtoH_v2(*mut c_void, u64, usize);
    cuLaunchKernel(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void);
    cuCtxSynchronize();
}

fn check(code: i32, what: &str) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(format!("{what}: CUDA error {code}")) }
}

/// One kernel argument.
#[derive(Clone, Copy)]
pub enum Arg {
    Pointer(u64),
    Float(f32),
    Unsigned(u32),
}

/// A device allocation, freed on drop.
pub struct Buffer<'gpu> {
    gpu: &'gpu Gpu,
    pub address: u64,
    bytes: usize,
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the address came from cuMemAlloc and is not used afterwards. A failure leaves nothing to do.
        unsafe { (self.gpu.api.cuMemFree_v2)(self.address) };
    }
}

impl Buffer<'_> {
    /// Copies the bytes of `values` to the start of the buffer.
    pub fn upload<T: Copy>(&self, values: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(values);
        if bytes > self.bytes {
            return Err("upload past the end of a device buffer".into());
        }
        // SAFETY: `values` is `bytes` long and the allocation holds at least as much.
        let code = unsafe { (self.gpu.api.cuMemcpyHtoD_v2)(self.address, values.as_ptr().cast(), bytes) };
        check(code, "upload")
    }

    pub fn download(&self, out: &mut [u8]) -> Result<(), String> {
        if out.len() > self.bytes {
            return Err("download past the end of a device buffer".into());
        }
        // SAFETY: the allocation holds at least `out.len()` bytes.
        let code = unsafe { (self.gpu.api.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(), self.address, out.len()) };
        check(code, "download")
    }
}

/// The first device, with its primary context current on this thread.
pub struct Gpu {
    api: Api,
    device: i32,
}

impl Gpu {
    pub fn open() -> Result<Self, String> {
        let api = Api::load()?;
        let (mut device, mut context) = (0, std::ptr::null_mut());
        // SAFETY: driver initialisation with valid out pointers.
        unsafe {
            check((api.cuInit)(0), "cuInit")?;
            check((api.cuDeviceGet)(&mut device, 0), "cuDeviceGet")?;
            check((api.cuDevicePrimaryCtxRetain)(&mut context, device), "context")?;
            check((api.cuCtxSetCurrent)(context), "context")?;
        }
        Ok(Self { api, device })
    }

    pub fn name(&self) -> Result<String, String> {
        let mut name = [0u8; 128];
        // SAFETY: the buffer holds 128 bytes.
        check(unsafe { (self.api.cuDeviceGetName)(name.as_mut_ptr().cast(), 128, self.device) }, "device name")?;
        Ok(String::from_utf8_lossy(&name).trim_end_matches('\0').to_string())
    }

    /// The kernel `name` of a PTX module. The module lives until the process ends.
    pub fn kernel(&self, ptx: &str, name: &str) -> Result<Handle, String> {
        let image = CString::new(ptx).map_err(|error| error.to_string())?;
        let name_c = CString::new(name).map_err(|error| error.to_string())?;
        let (mut module, mut function) = (std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: NUL-terminated image and name, valid out pointers.
        unsafe {
            check((self.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()), "module")?;
            check((self.api.cuModuleGetFunction)(&mut function, module, name_c.as_ptr()), name)?;
        }
        Ok(function)
    }

    pub fn buffer(&self, bytes: usize) -> Result<Buffer<'_>, String> {
        let mut address = 0;
        // SAFETY: valid out pointer.
        check(unsafe { (self.api.cuMemAlloc_v2)(&mut address, bytes) }, "cuMemAlloc")?;
        Ok(Buffer { gpu: self, address, bytes })
    }

    /// Launches `grid` blocks of `block` threads and waits for them. `args` are the kernel's parameters in order.
    pub fn run(&self, function: Handle, grid: u32, block: [u32; 2], args: &[Arg]) -> Result<(), String> {
        let mut values: Vec<Arg> = args.to_vec();
        let mut pointers: Vec<*mut c_void> = values
            .iter_mut()
            .map(|arg| match arg {
                Arg::Pointer(value) => std::ptr::from_mut(value).cast(),
                Arg::Float(value) => std::ptr::from_mut(value).cast(),
                Arg::Unsigned(value) => std::ptr::from_mut(value).cast(),
            })
            .collect();
        let (none, params) = (std::ptr::null_mut(), pointers.as_mut_ptr());
        // SAFETY: the argument list matches the kernel's parameters, checked by the one caller's layout.
        unsafe {
            let launch = self.api.cuLaunchKernel;
            check(
                launch(function, grid, 1, 1, block[0], block[1], 1, 0, none, params, std::ptr::null_mut()),
                "launch",
            )?;
            check((self.api.cuCtxSynchronize)(), "kernel")
        }
    }
}
