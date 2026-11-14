//! Start-up report of the CUDA devices and of the kernel set each one runs (operator log only, no behaviour).
//!
//! Every PTX asset of this crate is sealed for sm_120. A device of compute capability 12.x loads those images as they
//! are; a device of 8.6 <= cc < 12.0 loads the pinned sm_86 companions when the build has the `sm86` feature
//! (`arch_ptx`); anything else cannot load them. The report goes through the driver API directly (no context needed),
//! so it lists every device of the machine, not only the one in use.
#![allow(unsafe_code)]

/// One line per CUDA device, preceded by one line with the driver version. Empty when the driver cannot be loaded.
pub fn gpu_kernel_report() -> Vec<String> {
    imp::report()
}

/// The kernel set a device of compute capability (`major`, `minor`) runs, and the MMQ launch policy that follows from
/// it.
fn kernel_set(major: i32, minor: i32, sm86_build: bool) -> (&'static str, &'static str) {
    if major >= 12 {
        ("sealed sm_120 PTX, native", "stream-K grid")
    } else if (major, minor) >= (8, 6) {
        if sm86_build {
            ("pinned sm_86 companion PTX of the sealed sm_120 images", "one block per tile (stream-K off, STRA-235)")
        } else {
            ("NONE: this build has no sm_86 companions, the sealed sm_120 images cannot load", "-")
        }
    } else {
        ("NONE: compute capability below 8.6 is not supported", "-")
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod imp {
    use super::kernel_set;
    use std::ffi::{CStr, c_char, c_int, c_void};

    type Init = unsafe extern "C" fn(u32) -> c_int;
    type Count = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Get = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type Name = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
    type TotalMem = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
    type Attr = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type Version = unsafe extern "C" fn(*mut c_int) -> c_int;

    /// # Safety
    /// `T` must be the exact `extern "C"` signature of the named driver function.
    unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        // SAFETY: valid dlopen handle and a static C name.
        let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if address.is_null() {
            None
        } else {
            // SAFETY: function pointers and data pointers have the same size on the 64-bit targets; signature per
            // the caller.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
        }
    }

    /// The driver entry points the report calls.
    struct Api {
        init: Init,
        count: Count,
        get: Get,
        name: Name,
        total: TotalMem,
        attr: Attr,
        version: Version,
    }

    pub(super) fn report() -> Vec<String> {
        // SAFETY: fixed library name; the handle is closed below.
        let handle = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            return Vec::new();
        }
        let lines = load_api(handle).and_then(|api| device_lines(&api));
        // SAFETY: the handle returned above, closed exactly once.
        unsafe {
            libc::dlclose(handle);
        }
        lines.unwrap_or_default()
    }

    fn load_api(handle: *mut c_void) -> Option<Api> {
        // SAFETY: fixed driver symbol names, paired with their documented signatures.
        unsafe {
            Some(Api {
                init: symbol::<Init>(handle, c"cuInit")?,
                count: symbol::<Count>(handle, c"cuDeviceGetCount")?,
                get: symbol::<Get>(handle, c"cuDeviceGet")?,
                name: symbol::<Name>(handle, c"cuDeviceGetName")?,
                total: symbol::<TotalMem>(handle, c"cuDeviceTotalMem_v2")?,
                attr: symbol::<Attr>(handle, c"cuDeviceGetAttribute")?,
                version: symbol::<Version>(handle, c"cuDriverGetVersion")?,
            })
        }
    }

    fn device_lines(api: &Api) -> Option<Vec<String>> {
        let sm86_build = cfg!(feature = "sm86");
        let mut lines = Vec::new();
        let (mut n, mut v) = (0, 0);
        // SAFETY: valid writable outputs for every driver call below; devices are queried by ordinals the driver
        // just counted.
        unsafe {
            if (api.init)(0) != 0 || (api.count)(&mut n) != 0 {
                return None;
            }
            let _ = (api.version)(&mut v);
            lines.push(format!(
                "gpu: CUDA driver {}.{}, {n} device(s), sm_86 companions in this build: {}, chain kernels: {}",
                v / 1000,
                v % 1000 / 10,
                if sm86_build { "yes" } else { "no" },
                crate::settings::var("LELEKA_CHAIN").unwrap_or_else(|_| "default".to_owned())
            ));
            for ordinal in 0..n {
                let mut dev = 0;
                if (api.get)(&mut dev, ordinal) != 0 {
                    continue;
                }
                lines.push(device_line(api, ordinal, dev, sm86_build));
            }
        }
        Some(lines)
    }

    /// The `gpu <ordinal>` line of one device: name, compute capability, SM count, memory and the kernel set.
    fn device_line(api: &Api, ordinal: c_int, dev: c_int, sm86_build: bool) -> String {
        // SAFETY: valid writable outputs for every driver call below; `dev` was just returned by the driver.
        unsafe {
            let mut label = [0 as c_char; 128];
            let label = if (api.name)(label.as_mut_ptr(), 128, dev) == 0 {
                CStr::from_ptr(label.as_ptr()).to_string_lossy().into_owned()
            } else {
                "unknown model".to_owned()
            };
            let (mut major, mut minor, mut sms, mut bytes) = (0, 0, 0, 0usize);
            let _ = (api.attr)(&mut major, 75, dev);
            let _ = (api.attr)(&mut minor, 76, dev);
            let _ = (api.attr)(&mut sms, 16, dev);
            let _ = (api.total)(&mut bytes, dev);
            let (set, mmq) = kernel_set(major, minor, sm86_build);
            format!(
                "gpu {ordinal}: {label}, cc {major}.{minor}, {sms} SMs, {:.1} GiB; \
                 kernels: {set}; MMQ launch: {mmq}",
                bytes as f64 / f64::from(1u32 << 30)
            )
        }
    }
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
mod imp {
    pub(super) fn report() -> Vec<String> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::kernel_set;

    #[test]
    fn the_kernel_set_follows_the_compute_capability() {
        assert_eq!(kernel_set(12, 0, false).0, "sealed sm_120 PTX, native");
        assert!(kernel_set(8, 6, true).0.contains("sm_86 companion"));
        assert!(kernel_set(8, 9, true).0.contains("sm_86 companion"));
        assert!(kernel_set(8, 6, false).0.starts_with("NONE"));
        assert!(kernel_set(7, 5, true).0.starts_with("NONE"));
    }

    #[test]
    fn the_report_never_panics_without_a_driver() {
        for line in super::gpu_kernel_report() {
            eprintln!("{line}");
            assert!(line.starts_with("gpu"));
        }
    }
}
