//! GPU load for the operator (`leleka status`): utilisation, VRAM, power and clock through NVML, loaded with `dlopen`
//! so a host without the library simply reports nothing. Read-only queries; nothing here touches a CUDA context.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NvmlSample {
    pub index: u32,
    pub util_pct: u32,
    pub mem_util_pct: u32,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub power_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub temp_c: Option<u32>,
    pub name: Option<String>,
}

/// A reusable handle to NVML's device `index`; `None` when the library, the symbols or the device are missing.
pub struct Nvml(imp::Handle);

impl Nvml {
    pub fn open(index: u32) -> Option<Nvml> {
        imp::Handle::open(index).map(Nvml)
    }
    pub fn sample(&self) -> Option<NvmlSample> {
        self.0.sample()
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod imp {
    use super::NvmlSample;
    use libc::{c_int, c_uint, c_void};

    type Init = unsafe extern "C" fn() -> c_int;
    type GetHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
    #[repr(C)]
    #[derive(Default)]
    struct Utilization {
        gpu: c_uint,
        memory: c_uint,
    }
    #[repr(C)]
    #[derive(Default)]
    struct MemoryInfo {
        total: u64,
        free: u64,
        used: u64,
    }
    type GetUtilization = unsafe extern "C" fn(*mut c_void, *mut Utilization) -> c_int;
    type GetMemory = unsafe extern "C" fn(*mut c_void, *mut MemoryInfo) -> c_int;
    type GetPower = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    type GetClock = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type GetTemperature = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    type GetName = unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_char, c_uint) -> c_int;
    const NVML_CLOCK_SM: c_uint = 1;
    const NVML_TEMPERATURE_GPU: c_uint = 0;

    pub(super) struct Handle {
        library: *mut c_void,
        device: *mut c_void,
        index: u32,
        utilization: GetUtilization,
        memory: GetMemory,
        power: Option<GetPower>,
        clock: Option<GetClock>,
        temperature: Option<GetTemperature>,
        name: Option<String>,
    }

    // SAFETY: NVML's query functions are thread-safe after nvmlInit; the handle is plain data and the library stays loaded.
    unsafe impl Send for Handle {}
    unsafe impl Sync for Handle {}

    fn symbol(library: *mut c_void, name: &std::ffi::CStr) -> Option<*mut c_void> {
        // SAFETY: a live dlopen handle and a static C name.
        let address = unsafe { libc::dlsym(library, name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }

    impl Handle {
        pub(super) fn open(index: u32) -> Option<Handle> {
            // SAFETY: fixed library names and flags.
            let library = unsafe {
                let first = libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if first.is_null() {
                    libc::dlopen(c"libnvidia-ml.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
                } else {
                    first
                }
            };
            if library.is_null() {
                return None;
            }
            let built = (|| {
                // SAFETY: each transmute names the documented NVML C signature of the symbol it loads.
                unsafe {
                    let init: Init = std::mem::transmute(symbol(library, c"nvmlInit_v2")?);
                    let get_handle: GetHandle = std::mem::transmute(symbol(library, c"nvmlDeviceGetHandleByIndex_v2")?);
                    let utilization: GetUtilization = std::mem::transmute(symbol(library, c"nvmlDeviceGetUtilizationRates")?);
                    let memory: GetMemory = std::mem::transmute(symbol(library, c"nvmlDeviceGetMemoryInfo")?);
                    let power = symbol(library, c"nvmlDeviceGetPowerUsage").map(|p| std::mem::transmute::<*mut c_void, GetPower>(p));
                    let clock = symbol(library, c"nvmlDeviceGetClockInfo").map(|p| std::mem::transmute::<*mut c_void, GetClock>(p));
                    let temperature = symbol(library, c"nvmlDeviceGetTemperature").map(|p| std::mem::transmute::<*mut c_void, GetTemperature>(p));
                    let get_name = symbol(library, c"nvmlDeviceGetName").map(|p| std::mem::transmute::<*mut c_void, GetName>(p));
                    if init() != 0 {
                        return None;
                    }
                    let mut device: *mut c_void = std::ptr::null_mut();
                    if get_handle(index, &mut device) != 0 || device.is_null() {
                        return None;
                    }
                    // The board name does not change: read it once.
                    let name = get_name.and_then(|f| {
                        let mut buffer = [0 as std::ffi::c_char; 96];
                        // SAFETY: a valid device handle and a buffer of the length passed.
                        (f(device, buffer.as_mut_ptr(), buffer.len() as c_uint) == 0)
                            .then(|| std::ffi::CStr::from_ptr(buffer.as_ptr()).to_string_lossy().into_owned())
                            .filter(|name| !name.is_empty())
                    });
                    Some(Handle { library, device, index, utilization, memory, power, clock, temperature, name })
                }
            })();
            if built.is_none() {
                // SAFETY: the reference this call opened.
                unsafe {
                    libc::dlclose(library);
                }
            }
            built
        }

        pub(super) fn sample(&self) -> Option<NvmlSample> {
            let mut utilization = Utilization::default();
            let mut memory = MemoryInfo::default();
            // SAFETY: valid device handle, correctly sized out-parameters.
            let (ok_util, ok_mem) = unsafe { ((self.utilization)(self.device, &mut utilization) == 0, (self.memory)(self.device, &mut memory) == 0) };
            if !ok_util && !ok_mem {
                return None;
            }
            let power_w = self.power.and_then(|f| {
                let mut milliwatts: c_uint = 0;
                // SAFETY: as above.
                (unsafe { f(self.device, &mut milliwatts) } == 0).then(|| f64::from(milliwatts) / 1000.0)
            });
            let sm_clock_mhz = self.clock.and_then(|f| {
                let mut mhz: c_uint = 0;
                // SAFETY: as above.
                (unsafe { f(self.device, NVML_CLOCK_SM, &mut mhz) } == 0).then_some(mhz)
            });
            let temp_c = self.temperature.and_then(|f| {
                let mut degrees: c_uint = 0;
                // SAFETY: as above.
                (unsafe { f(self.device, NVML_TEMPERATURE_GPU, &mut degrees) } == 0).then_some(degrees)
            });
            Some(NvmlSample {
                index: self.index,
                util_pct: utilization.gpu,
                mem_util_pct: utilization.memory,
                vram_used_mib: memory.used >> 20,
                vram_total_mib: memory.total >> 20,
                power_w,
                sm_clock_mhz,
                temp_c,
                name: self.name.clone(),
            })
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: the reference `open` took; NVML stays initialised for the process, which is harmless.
            unsafe {
                libc::dlclose(self.library);
            }
        }
    }
}

#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")))]
mod imp {
    use super::NvmlSample;
    pub(super) struct Handle;
    impl Handle {
        pub(super) fn open(_index: u32) -> Option<Handle> {
            None
        }
        pub(super) fn sample(&self) -> Option<NvmlSample> {
            None
        }
    }
}
